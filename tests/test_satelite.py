"""Tests del forward-looking con datos sintéticos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecl.models import pd_lifetime as L
from ecl.models import satelite as F


@pytest.fixture()
def hazards() -> pd.DataFrame:
    t = np.arange(1, 37)
    return pd.concat([pd.DataFrame({"plazo": 36, "decil": d, "t": t, "hd": np.where(t < 5, 0, 0.002 * d), "hp": 0.02,
                                    "factor": 1.2, "factor_lp": 0.9}) for d in (1, 5)], ignore_index=True)


@pytest.fixture()
def escenarios() -> pd.DataFrame:
    trim = [f"{a}Q{q}" for a in range(2019, 2023) for q in range(1, 5)][:13]
    return pd.DataFrame({"base": 4.0, "adverso": np.linspace(4.5, 7, 13), "severo": np.linspace(5, 10, 13)}, index=trim)


def test_factor_uno_en_calibracion(escenarios):
    assert F.factor_escenario(4.0, 0.14, 4.0) == pytest.approx(1)
    f = F.factores_mensuales(escenarios, 0.14, 4.0)
    assert len(f) == 36 and np.allclose(f.base, 1)
    assert f.trimestre.iloc[0] == "2019Q2" and f.trimestre.iloc[-1] == "2022Q1"  # abril de 2019 a marzo de 2022
    assert (f.trimestre.iloc[:3] == "2019Q2").all()
    assert F.factor_escenario(5.0, 0.14, 4.0) == pytest.approx(np.exp(0.14))


def test_escenarios_incompletos(escenarios):
    with pytest.raises(ValueError):
        F.factores_mensuales(escenarios.iloc[:5], 0.14, 4.0)


def test_sin_escenario_coincide_con_pd_lifetime(hazards):
    for edad in (0, 10, 30):
        for msd in (0, 4):
            np.testing.assert_allclose(F.pd_escenario(hazards, 36, 5, edad, np.ones(36), "multiplicativo", msd),
                                       L.pd_condicional_segmento(hazards, 36, 5, edad, meses_sin_default=msd))


def test_variantes():
    f = np.full(36, 2.0)
    m = F.multiplicador(1.2, 0.9, f[:24], 60, "multiplicativo")
    np.testing.assert_allclose(m[:12], 2.4)
    np.testing.assert_allclose(m[24:36], L.perfil_factor(1.2, 0.9, 60)[24:36])  # sin escenario después del horizonte
    np.testing.assert_allclose(m[36:], 0.9)
    r = F.multiplicador(1.2, 0.9, f[:24], 60, "reemplazo")
    np.testing.assert_allclose(r[:24], 2.4)
    np.testing.assert_allclose(r[24:], 0.9)
    with pytest.raises(ValueError):
        F.multiplicador(1.2, 0.9, f, 60, "otra")


def test_reemplazo_es_la_variante_final(hazards):
    assert F.VARIANTE_FINAL == "reemplazo"
    # sin escenario: nivel PIT durante el horizonte, sin reversión, y después el nivel largo
    m = F.multiplicador(1.2, 0.9, np.ones(36), 60)
    np.testing.assert_allclose(m[:36], 1.2)
    np.testing.assert_allclose(m[36:], 0.9)
    np.testing.assert_allclose(F.pd_escenario(hazards, 36, 5, 0, np.ones(36)),
                               F.pd_escenario(hazards, 36, 5, 0, np.ones(36), "reemplazo"))


def test_monotonia_y_ponderacion(hazards, escenarios):
    f = F.factores_mensuales(escenarios, 0.14, 4.0)
    for v in F.VARIANTES:
        pds = {n: F.pd_escenario(hazards, 36, 5, 6, f[n].to_numpy(), v, 4) for n in F.PESOS}
        for h in (12, 30):
            a = {n: p[:h].sum() for n, p in pds.items()}
            assert a["severo"] >= a["adverso"] >= a["base"]
        p = F.ponderar(pds)
        np.testing.assert_allclose(p, 0.6 * pds["base"] + 0.3 * pds["adverso"] + 0.1 * pds["severo"])
    assert sum(F.PESOS.values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        F.ponderar(pds, {"base": 0.6, "adverso": 0.3, "severo": 0.2})


def test_tabla_escenarios(hazards, escenarios):
    f = F.factores_mensuales(escenarios, 0.14, 4.0)
    t = F.tabla_escenarios(hazards[hazards.decil == 1], f)
    assert set(t.escenario) == {"base", "adverso", "severo", "ponderado"} and set(t.variante) == set(F.VARIANTES)
    assert (t.por_defecto == (t.variante == "reemplazo")).all() and t.por_defecto.mean() == pytest.approx(0.5)
    # una fila por mes remanente en cada combinación
    assert len(t) == sum(36 - e for e in range(36)) * 2 * 2 * 4
    g = t[(t.edad == 0) & (t.variante == "multiplicativo") & (t.meses_sin_default == 0)].pivot(index="k", columns="escenario", values="pd_marginal")
    np.testing.assert_allclose(g.ponderado, 0.6 * g.base + 0.3 * g.adverso + 0.1 * g.severo)


def test_satelite_recupera_pendiente():
    rng = np.random.default_rng(1)
    q = pd.date_range("2008-01-01", "2018-01-01", freq="QS")
    todos = pd.date_range("2008-01-01", "2019-01-01", freq="QS")
    u = pd.Series(np.r_[np.linspace(5, 10, 8), np.linspace(10, 4, len(todos) - 8)], index=todos)
    n = np.full(len(q), 50_000)
    t = pd.DataFrame({"trimestre": q, "n": n, "pd": 0.03})
    base = F.variables_macro(t.assign(tasa=0.03), u)
    lo = np.log(0.03 / 0.97) + 0.15 * (base.u12 - 6) + 0.1 * base.tendencia + rng.normal(0, 0.01, len(q))
    t["tasa"] = 1 / (1 + np.exp(-lo))
    s = F.ajustar(F.variables_macro(t, u))
    assert s.beta == pytest.approx(0.15, abs=0.02) and s.coeficientes["tendencia"] == pytest.approx(0.1, abs=0.02)
    assert s.n == len(q) and 3.5 < s.u_calibracion < 5
