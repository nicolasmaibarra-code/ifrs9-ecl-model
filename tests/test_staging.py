"""Tests de la asignación de stages con datos sintéticos."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ecl import staging as S
from ecl.models import pd_lifetime as L
from ecl.models.pd_12m import Binning, ModeloPD


@pytest.fixture()
def hazards() -> pd.DataFrame:
    t = np.arange(1, 37)
    return pd.concat([pd.DataFrame({"plazo": 36, "decil": d, "t": t, "hd": np.where(t < 5, 0, 0.001 * d), "hp": 0.02,
                                    "factor": 1.2, "factor_lp": 1.0}) for d in (1, 2, 10)], ignore_index=True)


def test_sicr_bordes():
    # (actual, originación): las dos condiciones incluyen el borde
    casos = [(0.02, 0.01, True), (0.0199, 0.01, False), (0.01, 0.005, True), (0.0099, 0.0049, True),
             (0.0098, 0.0049, False), (0.004, 0.001, False), (0.15, 0.10, False), (0.01, 0.01, False)]
    a, o, esperado = zip(*casos)
    assert S.es_sicr(a, o).tolist() == list(esperado)
    assert S.es_sicr(0.015, 0.01, ratio=1.5, piso=0.005) and not S.es_sicr(0.015, 0.01, ratio=1.5, piso=0.006)


def test_reglas_y_prioridad():
    d = pd.DataFrame([
        ("Current", False, False, 1, "sin aumento"),
        ("Current", True, False, 2, "SICR"),
        ("Current", False, True, 2, "hardship"),
        ("Current", True, True, 2, "SICR"),  # un solo motivo
        ("In Grace Period", False, False, 1, "sin aumento"),
        ("Late (16-30 days)", False, False, 2, "mora 16-30 días"),
        ("Late (16-30 days)", True, False, 2, "SICR"),  # el SICR va primero
        ("Late (31-120 days)", True, True, 3, "mora o default"),  # Stage 3 tiene prioridad
        ("Default", False, False, 3, "mora o default"),
    ], columns=["estado", "sicr", "hardship", "stage", "motivo"], index=range(10, 19))
    r = S.asignar_stage(d.estado, d.sicr, d.hardship)
    assert len(r) == len(d) and (r.index == d.index).all()
    assert r.stage.tolist() == d.stage.tolist() and r.motivo.tolist() == d.motivo.tolist()


def test_backstop_no_duplica(monkeypatch):
    # En estos datos más de 30 días ya es Stage 3. Si esa regla se achica, actúa el backstop.
    estado = ["Late (31-120 days)", "Late (31-120 days)", "Late (16-30 days)", "Default"]
    assert (S.asignar_stage(estado, [False] * 4, [False] * 4).motivo != "backstop 30 días").all()
    # 16-30 días va a Stage 2 por su propia regla, no por el backstop
    assert S.asignar_stage(["Late (16-30 days)"], [False], [False]).motivo.tolist() == ["mora 16-30 días"]
    monkeypatch.setattr(S, "ESTADOS_STAGE_3", ("Default",))
    r = S.asignar_stage(estado, [False, True, False, False], [False] * 4, ())
    assert r.stage.tolist() == [2, 2, 1, 3]
    assert r.motivo.tolist() == ["backstop 30 días", "SICR", "sin aumento", "mora o default"]


def test_estados_forzados_y_desconocidos():
    e = ["Current", "In Grace Period", "Late (16-30 days)", "Default"]
    # Caso base (decisión de Nico, 22/12/2026): 16-30 días a Stage 2 y Grace por la regla general
    assert S.ESTADOS_STAGE_2 == ("Late (16-30 days)",) and S.METODO_FINAL == "delta_mora"
    assert S.asignar_stage(e, [False] * 4, [False] * 4).stage.tolist() == [1, 1, 2, 3]
    assert S.asignar_stage(e, [False] * 4, [False] * 4, ()).stage.tolist() == [1, 1, 1, 3]
    assert S.asignar_stage(e, [False] * 4, [False] * 4, S.MORA_TEMPRANA).stage.tolist() == [1, 2, 2, 3]
    with pytest.raises(ValueError):
        S.asignar_stage(["Fully Paid"], [False], [False])


def test_fico_actual():
    r = S.fico_actual([700, 0, 0], [704, 499, 0])
    assert r[:2].tolist() == [702, 499] and np.isnan(r[2])


def test_pd_remanente_igual_a_pd_lifetime(hazards):
    for edad in (0, 10, 35):
        esperado = L.pd_condicional_segmento(hazards, 36, 2, edad).sum()
        assert S.pd_remanente(hazards, 36, 2, edad)[0] == pytest.approx(esperado)
    p = S.pd_remanente(hazards, 36, 2, 10, [-1, 0, 1])
    assert p[0] < p[1] < p[2]


def test_anualizar():
    assert S.anualizar(0.1, 12) == pytest.approx(0.1)
    assert S.anualizar(1 - 0.9**2, 24) == pytest.approx(0.1)


def test_pd_anualizada_vectorizada(hazards):
    plazo, decil, edad, x = [36] * 4, [1, 2, 2, 10], [0, 10, 35, 20], [0.0, 0.37, -0.52, 1.0]
    r = S.pd_anualizada(hazards, plazo, decil, edad, x)
    esperado = [S.anualizar(S.pd_remanente(hazards, *k[:3], k[3])[0], 36 - k[2]) for k in zip(plazo, decil, edad, x)]
    np.testing.assert_allclose(r, esperado, rtol=1e-3)
    with pytest.raises(ValueError):
        S.pd_anualizada(hazards, [36], [1], [0], 9)


def test_staging_completo(hazards, tmp_path: Path):
    con = duckdb.connect()
    con.execute("""CREATE TABLE p AS SELECT * FROM (VALUES
        ('igual', 'Current', 100.0, 700.0, 704.0, 700.0, 704.0, 'N', DATE '2018-03-01', TRUE),
        ('cae', 'Current', 100.0, 700.0, 704.0, 0.0, 499.0, 'N', DATE '2018-03-01', TRUE),
        ('sin_dato', 'Current', 100.0, 700.0, 704.0, 0.0, 0.0, 'N', DATE '2018-03-01', TRUE),
        ('vencido', 'Late (31-120 days)', 5.0, 700.0, 704.0, 560.0, 564.0, 'N', DATE '2016-01-01', TRUE),
        ('default', 'Default', 50.0, 700.0, 704.0, 560.0, 564.0, 'N', DATE '2018-03-01', FALSE),
        ('hardship', 'In Grace Period', 50.0, 700.0, 704.0, 700.0, 704.0, 'Y', DATE '2018-03-01', TRUE),
        ('saldo_cero', 'Current', 0.0, 700.0, 704.0, 700.0, 704.0, 'N', DATE '2018-03-01', TRUE))
        t(id, loan_status_base, out_prncp, fico_range_low, fico_range_high, last_fico_range_low, last_fico_range_high, hardship_flag, issue_d, es_vivo)""")
    dev, eve = tmp_path / "dev.parquet", tmp_path / "eve.parquet"
    con.execute(f"COPY (SELECT *, 36 AS term, 'B' AS grade, 'n' AS pymnt_plan, DATE '2019-03-01' AS last_pymnt_d FROM p) TO '{dev}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT id, 0.03 AS pd12, 2 AS decil FROM p) TO '{eve}' (FORMAT PARQUET)")
    c = S.cargar_cartera(con, dev, eve)
    assert set(c.id) == {"igual", "cae", "sin_dato", "vencido", "default", "hardship"}  # sin saldo 0
    x = c.set_index("id")
    assert x.edad["vencido"] == 35 and x.remanente["vencido"] == 1 and x.remanente["igual"] == 24
    assert x.delta_fico["sin_dato"] == 0 and x.delta_fico["cae"] == 499 - 702

    b = Binning("fico_medio", False, cortes=[680.0], n=[1, 1], defaults=[1, 1], woe=[-0.3, 0.6])
    modelo = ModeloPD(-3.0, {"fico_medio": -0.5}, {"fico_medio": b})
    r = S.calcular_staging(c, hazards, modelo, [0.01], {"delta_originacion": -0.001, "delta_mora": -0.01}).set_index("id")
    assert r.loc["igual", ["pd_actual_reemplazo", "pd_actual_delta_mora"]].tolist() == pytest.approx([r.pd_orig["igual"]] * 2)
    assert r.stage_delta_mora.to_dict() == {"igual": 1, "cae": 2, "sin_dato": 1, "vencido": 3, "default": 3, "hardship": 2}
    assert r.stage_delta_originacion["cae"] == 1 and r.stage_reemplazo["cae"] == 1
    # El stage final es el del método de mora temprana
    assert (r.stage == r.stage_delta_mora).all() and (r.motivo == r.motivo_delta_mora).all()
    assert np.allclose(r.pd_actual, r.pd_actual_delta_mora)
    assert len(pd.read_parquet(S.guardar_staging(con, r.reset_index(), tmp_path / "s.parquet"))) == 6


def test_reemplazo_cambia_solo_el_aporte_del_fico():
    b = Binning("fico_medio", False, cortes=[680.0], n=[1, 1], defaults=[1, 1], woe=[-0.3, 0.6])
    otra = Binning("dti", False, cortes=[20.0], n=[1, 1], defaults=[1, 1], woe=[0.2, -0.2])
    m = ModeloPD(-3.0, {"fico_medio": -0.5, "dti": -1.0}, {"fico_medio": b, "dti": otra})
    d = pd.DataFrame({"fico_medio": [702.0, 702.0], "dti": [10.0, 30.0]})
    c = pd.DataFrame({"fico_orig": d.fico_medio, "delta_fico": [-150.0, 0.0], "pd12": m.predecir(d), "decil": [1, 1]})
    r = S.decil_con_fico_actual(c, m, [0.04])
    np.testing.assert_allclose(r.pd12, m.predecir(d.assign(fico_medio=[552.0, 702.0])), rtol=1e-6)
    assert r.decil.tolist() == [1 + int(r.pd12[0] > 0.04), 1]


def test_pendientes():
    rng = np.random.default_rng(0)
    n = 60000
    b = Binning("fico_medio", False, cortes=[700.0], n=[1, 1], defaults=[1, 1], woe=[-0.3, 0.3])
    m = ModeloPD(-2.0, {"fico_medio": -0.5}, {"fico_medio": b})
    f = rng.uniform(660, 800, n)
    y = rng.random(n) < 1 / (1 + np.exp(2 + 0.01 * (f - 700)))
    assert S.pendiente_originacion(pd.DataFrame({"fico_medio": f, "default_12m": y}), m) == pytest.approx(-0.01, abs=0.001)
    pd12, delta = rng.uniform(0.01, 0.1, n), rng.normal(0, 40, n)
    mora = rng.random(n) < 1 / (1 + np.exp(2 + 0.015 * delta))
    c = pd.DataFrame({"estado": np.where(mora, "In Grace Period", "Current"), "fico_actual": 700.0, "pd12": pd12, "delta_fico": delta})
    assert S.pendiente_mora_temprana(c) == pytest.approx(-0.015, abs=0.001)
