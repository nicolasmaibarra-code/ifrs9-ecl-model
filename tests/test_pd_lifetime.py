"""Tests de la PD lifetime con hazards conocidos y préstamos sintéticos."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ecl.models import pd_lifetime as L


def test_estructura_temporal_a_mano():
    e = L.estructura_temporal([0.1, 0.2], [0.1, 0.0])
    assert e.supervivencia.tolist() == pytest.approx([0.8, 0.64])
    assert e.pd_marginal.tolist() == pytest.approx([0.1, 0.16])
    assert e.pd_acumulada.iloc[-1] == pytest.approx(0.26)
    assert e.prepago_acumulado.iloc[-1] == pytest.approx(0.1)


def test_hazard_constante_tiene_forma_cerrada():
    hd, hp, n = 0.01, 0.02, 36
    e = L.estructura_temporal(np.full(n, hd), np.full(n, hp))
    assert e.supervivencia.iloc[-1] == pytest.approx(0.97**n)
    assert e.pd_acumulada.iloc[-1] == pytest.approx(hd / (hd + hp) * (1 - 0.97**n))


def test_los_decrementos_suman_uno():
    rng = np.random.default_rng(0)
    e = L.estructura_temporal(rng.uniform(0, 0.05, 60), rng.uniform(0, 0.05, 60))
    assert np.allclose(e.supervivencia + e.pd_acumulada + e.prepago_acumulado, 1)


def test_el_prepago_reduce_la_pd():
    hd = np.full(36, 0.01)
    con, sin = (L.estructura_temporal(hd, np.full(36, hp)).pd_acumulada.iloc[-1] for hp in (0.02, 0.0))
    assert con < sin


def test_hazards_invalidos():
    with pytest.raises(ValueError):
        L.estructura_temporal([0.6], [0.5])


def test_factor_pit():
    hd, hp = np.r_[np.zeros(4), np.full(32, 0.004)], np.full(36, 0.02)
    k = L.factor_pit(hd, hp, 0.04)
    assert L.estructura_temporal(hd * k, hp).pd_acumulada[11] == pytest.approx(0.04, abs=1e-10)
    actual = L.estructura_temporal(hd, hp).pd_acumulada[11]
    assert L.factor_pit(hd, hp, actual) == pytest.approx(1)
    assert k > 0.04 / actual  # no es proporcional: más defaults dejan menos expuestos


def test_pd_condicional():
    rng = np.random.default_rng(1)
    hd, hp = rng.uniform(0, 0.02, 36), rng.uniform(0, 0.03, 36)
    e = L.estructura_temporal(hd, hp)
    np.testing.assert_allclose(L.pd_condicional(hd, hp, 0), e.pd_marginal)
    a = 10
    np.testing.assert_allclose(L.pd_condicional(hd, hp, a), e.pd_marginal[a:] / e.supervivencia[a - 1])
    assert len(L.pd_condicional(hd, hp, a, horizonte=12)) == 12
    assert len(L.pd_condicional(hd, hp, 30, horizonte=12)) == 6  # no pasa del plazo
    assert L.pd_condicional(hd, hp, 36).sum() == 0
    al_dia = L.pd_condicional(hd, hp, a, meses_sin_default=4)
    assert (al_dia[:4] == 0).all() and (al_dia[4:] > 0).all()
    assert L.pd_condicional(hd, hp, 0, meses_sin_default=0).sum() == pytest.approx(e.pd_acumulada.iloc[-1])


# id, issue_d, term, estado, último pago, mob_default
PRESTAMOS = [
    ("prepago", "2014-01-01", 36, "Fully Paid", "2015-01-01", None),
    ("prepago_mes_0", "2014-01-01", 36, "Fully Paid", "2014-01-01", None),
    ("borde_prepago", "2014-01-01", 36, "Fully Paid", "2016-11-01", None),  # mes 34
    ("borde_termino", "2014-01-01", 36, "Fully Paid", "2016-12-01", None),  # mes 35
    ("termino_tarde", "2014-01-01", 36, "Fully Paid", "2017-03-01", None),
    ("default", "2014-01-01", 36, "Charged Off", "2014-10-01", 14),
    ("default_tardio", "2014-01-01", 36, "Charged Off", "2016-11-01", 39),
    ("vivo", "2018-03-01", 36, "Current", "2019-03-01", None),
    ("vivo_vencido", "2015-12-01", 36, "Current", "2019-03-01", None),
    ("anterior", "2011-12-01", 36, "Fully Paid", "2014-12-01", None),
]


@pytest.fixture()
def eventos(tmp_path: Path):
    con = duckdb.connect()
    con.execute("CREATE TABLE p (id VARCHAR, issue_d DATE, term SMALLINT, loan_status_base VARCHAR, "
                "last_pymnt_d DATE, mob_default BIGINT)")
    con.executemany("INSERT INTO p VALUES (?, ?, ?, ?, ?, ?)", PRESTAMOS)
    ruta = tmp_path / "dev.parquet"
    con.execute(f"""COPY (SELECT *, YEAR(issue_d) AS cosecha, mob_default IS NOT NULL AS es_default,
        loan_status_base = 'Current' AS es_vivo, TRUE AS cohorte_resuelta, TRUE AS observado_12m,
        FALSE AS default_12m, 0.0 AS out_prncp FROM p) TO '{ruta}' (FORMAT PARQUET)""")
    con.execute(f"CREATE TABLE e AS SELECT *, 1 AS decil FROM ({L.sql_eventos(ruta, date(2019, 3, 1))})")
    return con


def test_causa_y_mes_de_salida(eventos):
    r = {i: (c, t) for i, c, t in eventos.execute("SELECT id, causa, t_salida FROM e").fetchall()}
    assert r == {
        "prepago": ("prepago", 12), "prepago_mes_0": ("prepago", 1), "borde_prepago": ("prepago", 34),
        "borde_termino": ("termino", 36), "termino_tarde": ("termino", 36),
        "default": ("default", 14), "default_tardio": ("default", 36),
        "vivo": ("censura", 12), "vivo_vencido": ("censura", 36),
    }


def test_exposicion_igual_al_panel_expandido(eventos):
    t = L.tabla_exposicion(eventos, "e")
    panel = eventos.execute("""SELECT m AS t, COUNT(*) AS n, COUNT(*) FILTER (WHERE causa = 'default' AND t_salida = m) AS d
        FROM e, range(1, 37) r(m) WHERE m <= t_salida GROUP BY 1 ORDER BY 1""").df()
    assert t.expuestos.tolist() == panel.n.tolist()
    assert t.defaults.tolist() == panel.d.tolist()
    assert t.prepagos.sum() == 3


def test_el_glm_recupera_hazards_conocidos():
    filas = []
    for plazo in L.PLAZOS:
        for decil in range(1, 11):
            t = np.arange(1, plazo + 1)
            hd = np.where(t < 5, 0, 0.002 * decil * (1 - np.exp(-t / 10)))
            hp = np.where(t < plazo - 1, 0.015 + 0.0002 * t, 0)
            s = np.r_[1, np.cumprod(1 - hd - hp)[:-1]]
            n = np.round(1e6 * s)
            filas.append(pd.DataFrame({"plazo": plazo, "decil": decil, "t": t, "expuestos": n,
                                       "defaults": np.round(n * hd), "prepagos": np.round(n * hp), "hd0": hd, "hp0": hp}))
    tabla = pd.concat(filas, ignore_index=True)
    d, ajuste = L.ajustar_hazards(tabla, "default")
    p, _ = L.ajustar_hazards(tabla, "prepago")
    assert set(ajuste) == set(L.PLAZOS)
    assert (d.hd[d.t < 5] == 0).all() and (p.hp[p.t >= p.plazo - 1] == 0).all()
    ok = d.hd0 > 0
    assert (d.hd / d.hd0)[ok].between(0.93, 1.07).all()
    ok = p.hp0 > 0
    assert (p.hp / p.hp0)[ok].between(0.97, 1.03).all()


def test_perfil_factor():
    np.testing.assert_allclose(L.perfil_factor(1.3, 1.3, 60), 1.3)
    p = L.perfil_factor(1.3, 0.9, 60)
    assert (p[:12] == 1.3).all() and (p[35:] == 0.9).all()
    assert p[11] == 1.3 and p[35] == 0.9  # t = 12 y t = 36
    assert p[23] == pytest.approx(1.3 - 0.4 * 12 / 24)
    assert (np.diff(p) <= 0).all()
    assert (L.perfil_factor(1.0, 1.5, 40, meses_pit=6, mes_reversion=18)[[5, 17]] == [1.0, 1.5]).all()
    with pytest.raises(ValueError):
        L.perfil_factor(1, 1, 10, meses_pit=20, mes_reversion=12)


def _hazards_sinteticos():
    filas = []
    for decil, nivel in ((1, 0.003), (2, 0.008)):
        t = np.arange(1, 37)
        filas.append(pd.DataFrame({"plazo": 36, "decil": decil, "t": t,
                                   "hd": np.where(t < 5, 0, nivel), "hp": np.full(36, 0.02)}))
    h = pd.concat(filas, ignore_index=True)
    idx = pd.MultiIndex.from_tuples([(36, 1), (36, 2)])
    return h, pd.Series([0.03, 0.08], idx), pd.Series([0.025, 0.06], idx)


def test_la_reversion_no_cambia_la_pd_12m():
    h, pd12, pd12_lp = _hazards_sinteticos()
    sin, con = L.escalar_pit(h, pd12), L.escalar_pit(h, pd12, pd12_lp)
    np.testing.assert_allclose(con[con.t == 12].pd_acumulada, pd12.to_numpy())
    np.testing.assert_allclose(con[con.t <= 12].pd_acumulada, sin[sin.t <= 12].pd_acumulada)
    assert (con[con.t == 36].pd_acumulada.to_numpy() < sin[sin.t == 36].pd_acumulada.to_numpy()).all()
    assert (sin.factor == sin.factor_lp).all()


def test_pd_condicional_con_reversion():
    h, pd12, pd12_lp = _hazards_sinteticos()
    h = L.escalar_pit(h, pd12, pd12_lp)
    g = h[h.decil == 2]
    # Desde la originación, el tiempo calendario coincide con la antigüedad
    np.testing.assert_allclose(L.pd_condicional_segmento(h, 36, 2, 0), g.pd_marginal)
    # Con antigüedad, el primer año hacia adelante va con factor PIT pleno
    k, a = g.factor.iloc[0], 20
    esperado = L.pd_condicional(g.hd.to_numpy() * k, g.hp.to_numpy(), a, 12)
    np.testing.assert_allclose(L.pd_condicional_segmento(h, 36, 2, a, 12), esperado)
