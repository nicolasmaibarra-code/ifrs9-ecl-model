"""Tests del motor de ECL con datos sintéticos."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from ecl import motor as E
from ecl.models import pd_lifetime as L
from ecl.models import satelite as F


@pytest.fixture()
def hazards() -> pd.DataFrame:
    t = np.arange(1, 37)
    return pd.concat([pd.DataFrame({"plazo": 36, "decil": d, "t": t, "hd": 0.002 * d, "hp": 0.015, "factor": 1.2, "factor_lp": 0.9})
                      for d in (1, 2)], ignore_index=True)


PD = np.full(30, 0.01)
EAD = np.linspace(1000, 100, 30)


def test_ecl_no_negativa_y_stage_3():
    for st in (1, 2, 3):
        assert E.ecl_prestamo(PD, EAD, 0.01, 0.9, st) >= 0
    assert E.ecl_prestamo(PD, EAD, 0.01, 0.9, 3) == pytest.approx(1000 * 0.9)
    assert E.ecl_prestamo(PD, EAD, 0.01, 0.9, 3, ead_actual=1234) == pytest.approx(1234 * 0.9)
    assert E.ecl_prestamo(np.zeros(30), EAD, 0.01, 0.9, 2) == 0


def test_horizonte_stage_1():
    s1 = E.ecl_prestamo(PD, EAD, 0.01, 0.9, 1)
    t = np.arange(1, 13)
    assert s1 == pytest.approx(0.9 * np.sum(0.01 * EAD[:12] * 1.01**-t))
    # cambiar la PD después del mes 12 no mueve la ECL de Stage 1, sí la de Stage 2
    p = PD.copy()
    p[12:] = 0.5
    assert E.ecl_prestamo(p, EAD, 0.01, 0.9, 1) == pytest.approx(s1)
    assert E.ecl_prestamo(p, EAD, 0.01, 0.9, 2) > E.ecl_prestamo(PD, EAD, 0.01, 0.9, 2) > s1


def test_vida_remanente_menor_a_12():
    p, e = PD[:7], EAD[:7]
    assert E.ecl_prestamo(p, e, 0.01, 0.9, 1) == pytest.approx(E.ecl_prestamo(p, e, 0.01, 0.9, 2))


def test_descuento():
    assert E.descuento(0.01, 0) == 1
    np.testing.assert_allclose(E.descuento(0.12 / 12, [1, 12]), [1 / 1.01, 1.01**-12])


def test_ponderacion_lineal():
    pds = {"base": PD, "adverso": 1.5 * PD, "severo": 2.2 * PD}
    ecl = {n: E.ecl_prestamo(p, EAD, 0.01, 0.9, 2) for n, p in pds.items()}
    assert E.ecl_prestamo(F.ponderar(pds), EAD, 0.01, 0.9, 2) == pytest.approx(E.ponderar_ecl(ecl))
    with pytest.raises(ValueError):
        E.ponderar_ecl(ecl, {"base": 0.5, "adverso": 0.3, "severo": 0.1})


def test_tabla_pd_coincide_con_satelite(hazards):
    esc = pd.DataFrame({"base": 4.0, "adverso": 6.0, "severo": 9.0}, index=[f"{a}Q{q}" for a in range(2019, 2023) for q in range(1, 5)][:13])
    fac = F.factores_mensuales(esc, 0.14, 4.0)
    t = E.agregar_ponderado(E.tabla_pd(hazards, {**E.CURVAS_REFERENCIA, **E.curvas_escenario(fac)}))
    ref = F.tabla_escenarios(hazards, fac, variantes=(F.VARIANTE_FINAL,))
    ref = ref.pivot_table(index=E.CLAVE_PD, columns="escenario", values="pd_marginal").reset_index()
    m = t.merge(ref, on=E.CLAVE_PD, suffixes=("", "_ref"))
    assert len(m) == len(t) == len(ref)
    for n in E.ESCENARIOS:
        np.testing.assert_allclose(m[n], m[f"{n}_ref"], rtol=1e-12)
    g = t[(t.decil == 2) & (t.edad == 5) & (t.meses_sin_default == 4)]
    np.testing.assert_allclose(g.sin_escenario, L.pd_condicional_segmento(hazards, 36, 2, 5, meses_sin_default=4))
    assert (t.largo_plazo.groupby([t.decil, t.edad, t.meses_sin_default]).sum() <= t.sin_escenario.groupby([t.decil, t.edad, t.meses_sin_default]).sum()).all()


def test_cartera_coincide_con_referencia(tmp_path, hazards):
    t = E.tabla_pd(hazards, E.CURVAS_REFERENCIA)
    prestamos = pd.DataFrame({"id": [1, 2, 3, 4], "plazo": 36, "decil": [1, 2, 2, 1], "edad": [0, 10, 30, 20],
                              "meses_sin_default": [4, 0, 4, 0], "tasa": [0.01, 0.015, 0.02, 0.01]})
    filas = []
    for r in prestamos.itertuples():
        n = 36 - r.edad
        filas.append(pd.DataFrame({"id": r.id, "t": np.arange(1, n + 1), "ead": np.linspace(5000, 50, n), "ead_cronograma": np.linspace(4000, 10, n)}))
    perfil = pd.concat(filas)
    ruta = tmp_path / "perfil.parquet"
    perfil.to_parquet(ruta)
    s = E.sumas_descontadas(duckdb.connect(), ruta, prestamos, t, ["sin_escenario"], ["ead", "ead_cronograma"])
    assert (s.meses == s.meses_con_pd).all()
    cartera = prestamos.assign(stage=[1, 2, 1, 3], out_prncp=[5000, 5000, 5000, 5000])
    ecl = E.ecl_cartera(cartera, s, 0.9, "sin_escenario")
    for i, r in enumerate(cartera.itertuples()):
        p = L.pd_condicional_segmento(hazards, 36, r.decil, r.edad, meses_sin_default=r.meses_sin_default)
        ref = E.ecl_prestamo(p, perfil[perfil.id == r.id].ead.to_numpy(), r.tasa, 0.9, r.stage, ead_actual=r.out_prncp)
        assert ecl[i] == pytest.approx(ref, rel=1e-9)
    assert (ecl >= 0).all()
    # el préstamo 3 tiene 6 meses de vida: Stage 1 y Stage 2 coinciden
    assert E.ecl_cartera(cartera, s, 0.9, "sin_escenario", stage=[2, 2, 2, 3])[2] == pytest.approx(ecl[2])


def test_resumen():
    df = pd.DataFrame({"id": range(4), "stage": [1, 1, 2, 3], "out_prncp": [100.0, 100, 100, 100], "ecl_ponderado": [1.0, 1, 10, 90]})
    r = E.resumen(df, "stage")
    assert list(r.stage) == ["1", "2", "3", "Total"]
    assert r.cobertura_ponderado.tolist() == pytest.approx([0.01, 0.1, 0.9, 0.255])


def test_tabla_desplazada(hazards):
    from ecl import staging as T

    base = E.tabla_pd(hazards, E.CURVAS_REFERENCIA)
    d = E.tabla_pd_desplazada(hazards, E.CURVAS_REFERENCIA, [0.0, 0.7])
    cero = d[d.desplazamiento == 0].drop(columns="desplazamiento").reset_index(drop=True)
    pd.testing.assert_frame_equal(cero, base, check_dtype=False)
    # sin meses sin default, la PD acumulada coincide con la del staging
    g = d[(d.desplazamiento > 0.5) & (d.decil == 2) & (d.edad == 6) & (d.meses_sin_default == 0)]
    assert g.sin_escenario.sum() == pytest.approx(T.pd_remanente(hazards, 36, 2, 6, 0.7)[0])
    # con la curva de reversión y edad > 0, la PD acumulada también coincide (curva alineada por mes futuro)
    for edad in (13, 20):
        g = d[(d.desplazamiento > 0.5) & (d.decil == 1) & (d.edad == edad) & (d.meses_sin_default == 0)]
        assert g.sin_escenario.sum() == pytest.approx(T.pd_remanente(hazards, 36, 1, edad, 0.7)[0])


def test_stage_3_con_cura():
    assert E.ecl_prestamo(PD, EAD, 0.01, 0.9, 3, ead_actual=1000, pd_stage_3=0.8) == pytest.approx(720)
    with pytest.raises(ValueError):
        E.ecl_prestamo(PD, EAD, 0.01, 0.9, 3, pd_stage_3=1.2)
    cartera = pd.DataFrame({"id": [1, 2], "stage": [3, 3], "out_prncp": [1000.0, 500.0]})
    s = pd.DataFrame({"id": [1, 2], "s12_ponderado_ead": 0.0, "svida_ponderado_ead": 0.0})
    np.testing.assert_allclose(E.ecl_cartera(cartera, s, 0.9, pd_stage_3=[0.8, 1.0]), [720, 450])
    np.testing.assert_allclose(E.ecl_cartera(cartera, s, 0.9), [900, 450])


def test_tasa_charge_off():
    # flujo de 100 charge offs por cohorte; la cohorte 2 ya dio 20 y tiene 100 en mora: 80 %
    co = pd.DataFrame({"meses": [0, 1, 2, 3, 4, 5, 6], "charge_off": [5, 10, 20, 30, 60, 99, 100],
                       "mora_31_120": [50, 60, 90, 60, 45, 1, 0], "mora_temprana": [200, 150, 10, 0, 0, 0, 0]})
    t = E.tasa_charge_off(co, 100.0).set_index("tramo")
    assert t.tasa["2"] == pytest.approx(0.8)
    assert t.tasa["3"] == pytest.approx(70 / 60 if 70 / 60 <= 1 else 1.0)
    assert t.tasa["4+"] == pytest.approx(40 / 45)  # solo la cohorte 4, no las cerradas
    assert t.tasa["0-1"] == t.tasa["2"] and t.tasa.between(0, 1).all()
    p = E.pd_stage_3(["Late (31-120 days)"] * 5 + ["Default"], [0, 2, 3, 7, np.nan, 2], t.reset_index())
    np.testing.assert_allclose(p, [0.8, 0.8, 1.0, 40 / 45, 1.0, 1.0])
    assert list(E.meses_desde_ultimo_pago(["2019-01-01", "2018-11-01"], "2019-03-01")) == [2, 4]
