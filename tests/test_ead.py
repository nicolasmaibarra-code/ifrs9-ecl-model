"""Tests de la EAD con préstamos sintéticos."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ecl.models import ead as E


def test_anuidad_contra_forma_cerrada_y_recursion():
    s0, r, n = 10000.0, 0.01, 36
    c = float(E.cuota_francesa(s0, r, n))
    assert c == pytest.approx(332.14, abs=0.01)
    t = np.arange(n + 1)
    esperado = s0 * ((1 + r) ** n - (1 + r) ** t) / ((1 + r) ** n - 1)
    np.testing.assert_allclose(E.saldo(s0, r, c, t), esperado, atol=0.011)
    assert E.saldo(s0, r, c, n) == 0  # cancelado al plazo
    s = [s0]
    for _ in range(n):
        s.append(max((s[-1] * (1 + r) - c) * (1 - 0.02), 0))
    np.testing.assert_allclose(E.saldo(s0, r, c, t, adelanto=0.02), s, atol=0.011)


def test_tasa_cero():
    assert float(E.cuota_francesa(1200, 0, 12)) == pytest.approx(100)
    assert E.saldo(1200, 0, 100, [0, 6, 12]).tolist() == pytest.approx([1200, 600, 0])


def test_perfil_corta_cuando_se_cancela_antes():
    # Quedan 24 meses de plazo, pero con prepagos previos la cuota lo cancela en 5
    p = E.perfil(500, 0.01, 110, 24, cuotas_impagas=0)
    assert p[0] == 500 and (np.diff(p[:5]) < 0).all()
    assert (p[:5] > 0).all() and (p[5:] == 0).all()
    assert (p >= 0).all()
    base = E.perfil(500, 0.01, 110, 24)  # con 4 impagas, se cancela 4 meses después
    assert (base[:9] > 0).all() and (base[9:] == 0).all()


def test_perfil_opciones():
    c = float(E.cuota_francesa(1000, 0.02, 12))
    cronograma = E.perfil(1000, 0.02, c, 12, cuotas_impagas=0)
    assert len(cronograma) == 12 and cronograma[0] == 1000
    # El caso base son las 4 cuotas impagas: último pago + 5 meses
    base = E.perfil(1000, 0.02, c, 12)
    assert E.CUOTAS_IMPAGAS == 4 and (base[:5] == 1000).all()
    np.testing.assert_allclose(base[4:], cronograma[:8])
    np.testing.assert_allclose(E.perfil(1000, 0.02, c, 12, interes_devengado=True), base * 1.02)
    assert (E.perfil(1000, 0.02, c, 12, adelanto=0.01)[5:] < base[5:]).all()


def test_tasa_adelanto():
    k, e = np.array([6, 12, 24]), np.array([900.0, 800.0, 500.0])
    assert E.tasa_adelanto(k, e, e * 0.99**k) == pytest.approx(0.01)
    assert E.tasa_adelanto(k, e, e) == pytest.approx(0, abs=1e-10)


# id, issue_d, plazo, estado, monto, cuota, saldo, último pago
PRESTAMOS = [
    ("al_dia", "2018-03-01", 36, "Current", 10000, 332.14, 7055.84, "2019-03-01"),
    ("adelantado", "2018-03-01", 36, "Current", 10000, 332.14, 1000, "2019-03-01"),
    ("saldo_cero", "2018-03-01", 36, "Current", 10000, 332.14, 0, "2019-03-01"),
    ("vencido", "2016-01-01", 36, "Late (31-120 days)", 10000, 332.14, 600, "2018-12-01"),
    ("sin_cuota", "2018-03-01", 36, "Current", 10000, None, 7055.84, "2019-03-01"),
    ("cancelado", "2018-03-01", 36, "Fully Paid", 10000, 332.14, 0, "2019-01-01"),
]


@pytest.fixture()
def cartera(tmp_path: Path):
    con = duckdb.connect()
    con.execute("CREATE TABLE p (id VARCHAR, issue_d DATE, term SMALLINT, loan_status_base VARCHAR, funded_amnt DOUBLE, "
                "installment DOUBLE, out_prncp DOUBLE, last_pymnt_d DATE)")
    con.executemany("INSERT INTO p VALUES (?, ?, ?, ?, ?, ?, ?, ?)", PRESTAMOS)
    dev = tmp_path / "dev.parquet"
    con.execute(f"COPY (SELECT *, 12.0 AS int_rate, loan_status_base <> 'Fully Paid' AS es_vivo FROM p) TO '{dev}' (FORMAT PARQUET)")
    pre = E.guardar_prestamos(con, dev, tmp_path / "prestamos.parquet")
    per = E.guardar_perfil(con, pre, tmp_path / "perfil.parquet")
    return pd.read_parquet(pre).set_index("id"), pd.read_parquet(per)


def test_prestamos(cartera):
    p, _ = cartera
    assert set(p.index) == {"al_dia", "adelantado", "saldo_cero", "vencido", "sin_cuota"}
    assert p.saldo_cero.to_dict() == {"al_dia": False, "adelantado": False, "saldo_cero": True, "vencido": False, "sin_cuota": False}
    assert p.remanente["al_dia"] == 24 and p.remanente["vencido"] == 1 and p.vencido["vencido"]
    assert p.cuota_recalculada["sin_cuota"] and p.cuota["sin_cuota"] == pytest.approx(332.14, abs=0.01)
    assert E.saldo_esperado(p.loc[["al_dia"]])[0] == pytest.approx(7055.84, abs=0.05)


def test_perfil_sql_igual_a_python(cartera):
    p, per = cartera
    assert "saldo_cero" not in set(per.id)
    assert (per.ead >= 0).all() and (per.ead >= per.ead_cronograma).all()
    assert (per[per.t == 1].set_index("id").ead - p[~p.saldo_cero].out_prncp).abs().max() < 1e-3
    for i, g in per.sort_values("t").groupby("id"):
        x = p.loc[i]
        for col, k in (("ead", E.CUOTAS_IMPAGAS), ("ead_cronograma", 0)):
            np.testing.assert_allclose(g[col], E.perfil(x.out_prncp, x.tasa, x.cuota, x.remanente, k)[: len(g)], rtol=1e-5, atol=0.011)
    assert (per[per.id == "vencido"].t == 1).all()
    adelantado = per[per.id == "adelantado"]
    assert (adelantado.ead_cronograma > 0).sum() == 4  # 1000 / 332: se cancela en la cuarta cuota
    assert adelantado.t.max() == 8 < p.remanente["adelantado"]


def test_perfil_sql_con_adelanto(cartera, tmp_path: Path):
    p, _ = cartera
    con = duckdb.connect()
    d = con.execute(E.sql_perfil(tmp_path / "prestamos.parquet", adelanto=np.float64(0.01)) + " AND id = 'al_dia' ORDER BY t").df()
    x = p.loc["al_dia"]
    np.testing.assert_allclose(d.ead, E.perfil(x.out_prncp, x.tasa, x.cuota, x.remanente, adelanto=0.01)[: len(d)], rtol=1e-5, atol=0.011)
