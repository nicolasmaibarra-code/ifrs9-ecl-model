"""Tests del modelo de PD 12m sobre datos sintéticos chicos."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ecl.data.columns import COMPORTAMIENTO, ORIGINACION, RESULTADO
from ecl.models import pd_12m as M


@pytest.fixture(scope="module")
def datos() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 20_000
    df = pd.DataFrame({
        "fico_medio": rng.normal(700, 30, n),
        "dti": rng.uniform(0, 40, n),
        "ruido": rng.normal(size=n),
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "NONE"], n, p=[0.5, 0.499, 0.001]),
    })
    z = -2.5 - 0.025 * (df.fico_medio - 700) + 0.04 * (df.dti - 20) + 0.5 * (df.home_ownership == "RENT")
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df.loc[rng.random(n) < 0.1, "dti"] = np.nan
    return df


@pytest.fixture(scope="module")
def binnings(datos) -> dict[str, M.Binning]:
    return {v: M.ajustar_binning(datos[v], datos.y, v, v == "home_ownership")
            for v in ("fico_medio", "dti", "home_ownership", "ruido")}


def test_candidatas_solo_de_originacion():
    cand = set(M.variables_candidatas())
    assert cand - set(M.DERIVADAS) <= set(ORIGINACION)
    assert cand.isdisjoint(COMPORTAMIENTO + RESULTADO)
    assert cand.isdisjoint({"grade", "sub_grade", "int_rate", "installment", "issue_d"})
    # Toda exclusión tiene que existir en el diccionario: detecta errores de tipeo.
    assert {c for cols in M.EXCLUIDAS.values() for c in cols} <= set(ORIGINACION)


def test_calcular_woe():
    woe, iv = M.calcular_woe([100, 100], [10, 30])
    assert woe == pytest.approx([np.log((90 / 160) / (10 / 40)), np.log((70 / 160) / (30 / 40))])
    assert iv == pytest.approx((90 / 160 - 10 / 40) * woe[0] + (70 / 160 - 30 / 40) * woe[1])
    assert np.isfinite(M.calcular_woe([100, 100], [0, 30])[0]).all()


def test_binning_numerico_monotono(binnings):
    woe = binnings["fico_medio"].woe
    assert len(woe) > 2
    assert (np.diff(woe) > 0).all()  # más FICO, menos riesgo
    assert binnings["fico_medio"].iv > binnings["ruido"].iv


def test_bordes_y_faltantes():
    b = M.Binning("x", False, cortes=[1.0, 2.0], woe=[-1.0, 0.0, 1.0], woe_faltantes=0.5)
    assert b.transformar([0.9, 1.0, 1.9, 2.0, np.nan]).tolist() == [-1.0, 0.0, 0.0, 1.0, 0.5]


def test_conteos_del_binning(binnings, datos):
    b = binnings["dti"]
    assert sum(b.n) + b.n_faltantes == len(datos)
    assert sum(b.defaults) + b.defaults_faltantes == datos.y.sum()
    assert b.n_faltantes == datos.dti.isna().sum()
    assert b.woe_faltantes != 0  # 10 % de faltantes: tramo propio


def test_categorias_raras_y_nuevas_son_neutras(binnings):
    b = binnings["home_ownership"]
    assert set(b.categorias) == {"RENT", "MORTGAGE"}
    assert b.transformar(["NONE", "NUEVA", None]).tolist() == [0.0, 0.0, 0.0]
    assert b.transformar(["RENT"])[0] < b.transformar(["MORTGAGE"])[0]


def test_quitar_correlacionadas():
    rng = np.random.default_rng(1)
    a = rng.normal(size=1000)
    woe = pd.DataFrame({"a": a, "copia": a + rng.normal(scale=0.1, size=1000), "c": rng.normal(size=1000)})
    quedan, fuera = M.quitar_correlacionadas(woe, {"a": 0.1, "copia": 0.2, "c": 0.05})
    assert quedan == ["copia", "c"]
    assert fuera.variable.tolist() == ["a"]
    assert M.vif(woe[quedan]).max() < 1.1


def test_logistica_descarta_signo_contrario(binnings, datos):
    woe = pd.DataFrame({v: binnings[v].transformar(datos[v]) for v in ("fico_medio", "dti")})
    woe["invertida"] = -woe.fico_medio + np.random.default_rng(3).normal(scale=0.5, size=len(woe))
    r, fuera = M.ajustar_logistica(woe, datos.y)
    assert (r.params.drop("const") < 0).all()
    assert "invertida" in [f["variable"] for f in fuera]


def test_modelo_guardar_cargar_y_predecir(binnings, datos, tmp_path: Path):
    cols = ["fico_medio", "dti", "home_ownership"]
    woe = pd.DataFrame({v: binnings[v].transformar(datos[v]) for v in cols})
    r, _ = M.ajustar_logistica(woe, datos.y)
    coef = {k: float(v) for k, v in r.params.drop("const").items()}
    m = M.ModeloPD(float(r.params["const"]), coef, {v: binnings[v] for v in coef}, {"nota": "año"})
    p = m.predecir(datos)
    assert p.mean() == pytest.approx(datos.y.mean(), abs=1e-4)
    assert M.discriminacion(datos.y, p)["gini"] > 0.3
    m2 = M.ModeloPD.cargar(m.guardar(tmp_path / "modelo.json"))
    assert m2.info == {"nota": "año"}
    np.testing.assert_allclose(m2.predecir(datos), p)


def test_recalibracion_iguala_la_tasa_y_conserva_el_orden(binnings, datos):
    coef = {"fico_medio": -0.9, "dti": -0.8}
    m = M.ModeloPD(-2.5, coef, {v: binnings[v] for v in coef}, {"recalibrado": False})
    p, objetivo = m.predecir(datos), 0.15
    ajuste = M.ajuste_intercepto(p, objetivo)
    m2 = m.recalibrar(ajuste, ventana="prueba")
    p2 = m2.predecir(datos)

    assert p2.mean() == pytest.approx(objetivo, abs=1e-8)
    np.testing.assert_allclose(p2, M.desplazar_pd(p, ajuste))
    assert M.discriminacion(datos.y, p2)["auc"] == pytest.approx(M.discriminacion(datos.y, p)["auc"], abs=1e-12)
    assert m2.info == {"recalibrado": True, "ajuste_intercepto": ajuste, "ventana": "prueba"}
    assert m.intercepto == -2.5 and m.info == {"recalibrado": False}  # el original no cambia


def test_ajuste_intercepto_casos_borde():
    p = np.array([0.01, 0.05, 0.2])
    assert M.ajuste_intercepto(p, p.mean()) == pytest.approx(0, abs=1e-8)
    assert M.ajuste_intercepto(p, 0.02) < 0 < M.ajuste_intercepto(p, 0.3)
    with pytest.raises(ValueError):
        M.ajuste_intercepto(p, 0)


def test_psi():
    assert M.psi([10, 20, 70], [100, 200, 700]) == pytest.approx(0)
    assert M.psi([50, 50], [80, 20]) > 0.25


def test_calibracion_jeffreys():
    y = np.r_[np.ones(50), np.zeros(950)]  # tasa observada 5 %
    p = lambda pd_est: M.calibracion(y, np.full(1000, pd_est), []).p_jeffreys[0]
    assert p(0.02) < 0.01  # subestima
    assert p(0.10) > 0.99  # sobreestima
    assert 0.2 < p(0.05) < 0.8


def test_base_particion(tmp_path: Path):
    n = 4000
    cols = {c: "VARCHAR" if c in M.CATEGORICAS else "DATE" if c in ("issue_d", "earliest_cr_line") else "DOUBLE"
            for c in ORIGINACION}
    sel = ", ".join(f"CAST(NULL AS {t}) AS {c}" for c, t in cols.items()
                    if c not in ("issue_d", "dti", "loan_amnt", "annual_inc", "grade"))
    origen, destino = tmp_path / "dev.parquet", tmp_path / "base.parquet"
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT CAST(i AS VARCHAR) AS id,
        CAST(DATE '2011-12-01' + to_months(CAST(i % 80 AS INTEGER)) AS DATE) AS issue_d,
        YEAR(issue_d) AS cosecha, 'B' AS grade, i % 20 = 0 OR i % 20 = 7 AS default_12m,
        issue_d <= DATE '2018-03-01' AS observado_12m, CASE i % 3 WHEN 0 THEN 999.0 WHEN 1 THEN -1 ELSE 15 END AS dti,
        100.0 AS loan_amnt, CASE WHEN i % 2 = 0 THEN 0.0 ELSE 400 END AS annual_inc, {sel}
        FROM range({n}) t(i)) TO '{destino.with_name("dev.parquet")}' (FORMAT PARQUET)""")
    M.guardar_base(con, origen, destino)
    r = con.execute(f"""SELECT muestra, COUNT(*), AVG(default_12m), MIN(issue_d), MAX(issue_d)
                        FROM '{destino}' GROUP BY 1""").fetchall()
    r = {x[0]: x[1:] for x in r}
    assert set(r) == {"train", "test", "oot"}
    assert r["train"][0] / (r["train"][0] + r["test"][0]) == pytest.approx(0.7, abs=0.01)
    assert r["train"][1] == pytest.approx(r["test"][1], abs=0.005)
    assert min(r["train"][2], r["test"][2]) >= M.INICIO_DESARROLLO
    assert max(r["train"][3], r["test"][3]) < M.INICIO_OOT <= r["oot"][2]
    assert r["oot"][3] <= M.FIN_OOT
    assert con.execute(f"SELECT DISTINCT dti FROM '{destino}' ORDER BY 1").fetchall() == [(15.0,), (None,)]
    assert con.execute(f"SELECT DISTINCT monto_sobre_ingreso FROM '{destino}' ORDER BY 1").fetchall() == [(0.25,), (None,)]
