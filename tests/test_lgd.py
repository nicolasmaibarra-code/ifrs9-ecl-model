"""Tests de la LGD con datos sintéticos."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ecl.models import lgd as G


def test_lgd_realizada():
    assert G.lgd_realizada([1000], [100]).tolist() == pytest.approx([0.9])
    # 12 meses al 12 % anual: el recupero vale 1 / 1,01^12 hoy
    assert G.lgd_realizada([1000], [100], 0.12, 12)[0] == pytest.approx(1 - 100 / 1.01**12 / 1000)
    assert G.lgd_realizada([1000], [100], 0.12, 0)[0] == pytest.approx(0.9)
    assert G.lgd_realizada([100, 100], [150, -5]).tolist() == [0, 1]  # recorte
    lgd = G.lgd_realizada(np.full(3, 1000), np.full(3, 200), 0.1, np.array([0, 12, 24]))
    assert (np.diff(lgd) > 0).all()  # más espera, más pérdida
    with pytest.raises(ValueError):
        G.lgd_realizada([0], [10])


def test_preparador_numerico_y_categorico():
    x = pd.Series([1.0, 2.0, np.nan, 1000.0, np.nan] + [3.0] * 95)
    p = G.Preparador.ajustar(x, "mths_since_last_delinq")
    t = p.transformar(x)
    assert p.indicador_faltante and t.mths_since_last_delinq_faltante.sum() == 2
    assert t.mths_since_last_delinq.max() <= p.limites[1] and t.mths_since_last_delinq[2] == p.mediana
    assert not G.Preparador.ajustar(x, "dti").indicador_faltante
    c = pd.Series(["A"] * 120 + ["B"] * 79 + ["Z"])
    q = G.Preparador.ajustar(c, "grade")
    assert q.categorias == ["A", "B"] and q.hay_otras
    tq = q.transformar(pd.Series(["A", "B", "Z", "nueva"]))
    assert tq.columns.tolist() == ["grade=B", "grade=otras"]
    assert tq.to_numpy().tolist() == [[0, 0], [1, 0], [0, 1], [0, 1]]


def _sinteticos(n=20000, semilla=0):
    rng = np.random.default_rng(semilla)
    x = rng.normal(size=n)
    g = rng.choice(["A", "B", "C"], size=n)
    eta = 1.5 + 0.5 * x + np.select([g == "B", g == "C"], [0.3, -0.4], 0)
    mu = 1 / (1 + np.exp(-eta))
    # LGD en [0, 1] con masa en 1, como la real
    y = np.where(rng.random(n) < 0.2, 1.0, np.clip(rng.beta(mu * 10, (1 - mu) * 10), 0, 1))
    return pd.DataFrame({"dti": x, "grade": g, "lgd": y, "ead": rng.uniform(1000, 20000, n), "ruido": rng.normal(size=n)})


def test_fractional_logit_recupera_la_media_y_guarda(tmp_path: Path):
    d = _sinteticos()
    m = G.ModeloLGD.ajustar(d, ["dti", "grade"])
    p = m.predecir(d)
    assert p.mean() == pytest.approx(d.lgd.mean(), abs=1e-6)  # el GLM con constante iguala la media
    assert m.coeficientes["dti"] > 0 and m.coeficientes["grade=C"] < 0
    for g in "ABC":
        assert p[d.grade == g].mean() == pytest.approx(d.lgd[d.grade == g].mean(), abs=1e-3)
    ruta = m.guardar(tmp_path / "m.json")
    np.testing.assert_allclose(G.ModeloLGD.cargar(ruta).predecir(d), p)


def test_seleccion_elige_la_variable_con_senal():
    d = _sinteticos(semilla=1)
    s = G.seleccion_forward(d.iloc[:10000], d.iloc[10000:], ["ruido", "dti", "grade"])
    assert s.variable.iloc[1] == "dti" and "ruido" not in s.variable.tolist()
    assert (s.mejora.dropna() > 0).all()


def test_metricas_ponderadas():
    m = G.metricas([1, 0], [0.5, 0.5], [3, 1])
    assert m["mae"] == pytest.approx(0.5) and m["observada"] == pytest.approx(0.75) and m["predicha"] == 0.5


def test_base_desde_parquet(tmp_path: Path):
    con = duckdb.connect()
    filas = [  # id, estado, issue_d, funded, rec_prncp, recoveries, fee, last_pymnt_d
        ("viejo", "Charged Off", "2014-01-01", 10000, 4000, 1200, 200, "2015-01-01"),
        ("reciente", "Charged Off", "2018-01-01", 10000, 1000, 0, 0, "2018-06-01"),
        ("sin_ead", "Charged Off", "2015-01-01", 10000, 10000, 0, 0, "2016-01-01"),
        ("default", "Default", "2016-01-01", 10000, 3000, 0, 0, "2018-09-01"),
        ("anterior", "Charged Off", "2011-06-01", 10000, 3000, 500, 0, "2012-06-01"),
    ]
    con.execute("CREATE TABLE p (id VARCHAR, loan_status_base VARCHAR, issue_d DATE, funded_amnt DOUBLE, total_rec_prncp DOUBLE, "
                "recoveries DOUBLE, collection_recovery_fee DOUBLE, last_pymnt_d DATE)")
    con.executemany("INSERT INTO p VALUES (?, ?, ?, ?, ?, ?, ?, ?)", filas)
    vars_ = ", ".join(f"NULL::DOUBLE AS {v}" for v in G.candidatas() if v not in G.EXTRA and v not in ("decil_pd", "term"))
    origen, eventos = tmp_path / "dev.parquet", tmp_path / "ev.parquet"
    con.execute(f"""COPY (SELECT *, YEAR(issue_d) AS cosecha, 36 AS term, 12.0 AS int_rate, 'B' AS grade, 'N' AS debt_settlement_flag,
        NULL AS settlement_status, CAST(last_pymnt_d + INTERVAL 5 MONTH AS DATE) AS fecha_default_est,
        NULL::DATE AS earliest_cr_line, NULL::DOUBLE AS fico_range_low, NULL::DOUBLE AS fico_range_high,
        NULL::DOUBLE AS loan_amnt, NULL::DOUBLE AS annual_inc, {vars_} FROM p) TO '{origen}' (FORMAT PARQUET)""")
    con.execute(f"COPY (SELECT id, 0.05 AS pd12, 5 AS decil FROM p) TO '{eventos}' (FORMAT PARQUET)")
    d = G.guardar_base(con, origen, eventos, tmp_path / "lgd.parquet").set_index("id")
    assert set(d.index) == {"viejo", "reciente"}  # sin EAD, en estado Default y anteriores a 2012 quedan afuera
    assert d.loc["viejo", "ead"] == 6000 and d.loc["viejo", "recupero"] == 1000
    assert d.loc["viejo", "lgd_sin_descuento"] == pytest.approx(1 - 1000 / 6000)
    assert d.loc["viejo", "lgd"] == pytest.approx(1 - 1000 / 1.01**12 / 6000)
    assert d.loc["viejo", "completa"] and d.loc["viejo", "muestra"] == "desarrollo"
    assert not d.loc["reciente", "completa"] and d.loc["reciente", "muestra"] == "incompleta"
    assert d.loc["reciente", "lgd"] == 1


def test_recalibracion_ponderada_por_ead(tmp_path: Path):
    d = _sinteticos()
    m = G.ModeloLGD.ajustar(d, ["dti", "grade"])
    p = m.predecir(d)
    objetivo = 0.9
    ajuste = G.ajuste_intercepto(p, objetivo, d.ead)
    pit = m.recalibrar(ajuste, ventana="prueba")
    q = pit.predecir(d)
    assert np.average(q, weights=d.ead) == pytest.approx(objetivo, abs=1e-8)
    assert (np.argsort(p, kind="stable") == np.argsort(q, kind="stable")).all()  # el orden no cambia
    assert ((q > 0) & (q < 1)).all()
    np.testing.assert_allclose(m.predecir(d), p)  # el original queda igual
    assert pit.info["ajuste_intercepto"] == ajuste and "recalibrado" not in m.info
    np.testing.assert_allclose(G.ModeloLGD.cargar(pit.guardar(tmp_path / "pit.json")).predecir(d), q)
    # Si el objetivo ya es la media ponderada, no hay nada que ajustar
    assert G.ajuste_intercepto(p, np.average(p, weights=d.ead), d.ead) == pytest.approx(0, abs=1e-8)
    with pytest.raises(ValueError):
        G.ajuste_intercepto(p, 1.0, d.ead)
