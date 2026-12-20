"""Tests de default, fecha estimada y cohortes sobre préstamos sintéticos."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest

from ecl.data import cohortes as K

REPORTE = date(2019, 3, 1)

# id, issue_d, term, loan_status_base, last_pymnt_d, no_cumple_politica
PRESTAMOS = [
    ("pagado", "2015-01-01", 36, "Fully Paid", "2018-01-01", False),
    ("default_temprano", "2015-01-01", 36, "Charged Off", "2015-08-01", False),  # MOB 12
    ("default_mob13", "2015-01-01", 36, "Charged Off", "2015-09-01", False),  # MOB 13
    ("nunca_pago", "2016-01-01", 60, "Charged Off", None, False),  # MOB 5
    ("recortado", "2017-06-01", 36, "Default", "2018-12-01", False),  # 2019-05 -> 2019-03
    ("justo_en_reporte", "2017-06-01", 36, "Charged Off", "2018-10-01", False),
    ("vence_en_reporte", "2016-03-01", 36, "Current", "2019-03-01", False),
    ("vence_despues", "2016-04-01", 36, "Current", "2019-03-01", False),
    ("doce_meses_justos", "2018-03-01", 36, "Late (31-120 days)", "2018-12-01", False),
    ("once_meses", "2018-04-01", 36, "Charged Off", "2018-06-01", False),
    ("excepcion", "2008-01-01", 36, "Charged Off", "2008-06-01", True),
]


@pytest.fixture()
def origen(tmp_path: Path) -> Path:
    ruta = tmp_path / "loans.parquet"
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE t (id VARCHAR, issue_d DATE, term SMALLINT, loan_status_base VARCHAR, "
        "last_pymnt_d DATE, no_cumple_politica BOOLEAN)"
    )
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)", PRESTAMOS)
    con.execute(f"COPY t TO '{ruta}' (FORMAT PARQUET)")
    return ruta


@pytest.fixture()
def dev(origen: Path, tmp_path: Path) -> dict[str, dict]:
    con = duckdb.connect()
    destino = tmp_path / "salida" / "loans_dev.parquet"
    n = K.guardar_prestamos_dev(con, origen, destino)
    cur = con.execute(f"SELECT * FROM '{destino}'")
    cols = [d[0] for d in cur.description]
    filas = {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}
    assert n == len(filas)
    return filas


def test_fecha_reporte(origen: Path):
    assert K.obtener_fecha_reporte(duckdb.connect(), origen) == REPORTE


def test_excluye_excepciones_de_politica(dev):
    assert "excepcion" not in dev
    assert len(dev) == len(PRESTAMOS) - 1


def test_fecha_default_estimada(dev):
    assert dev["default_temprano"]["fecha_default_est"] == date(2016, 1, 1)
    assert dev["nunca_pago"]["fecha_default_est"] == date(2016, 6, 1)
    assert dev["nunca_pago"]["mob_default"] == 5


def test_solo_los_default_tienen_fecha(dev):
    for fila in dev.values():
        assert (fila["fecha_default_est"] is not None) == fila["es_default"]
        assert (fila["mob_default"] is not None) == fila["es_default"]


def test_recorte_a_la_fecha_de_reporte(dev):
    assert dev["recortado"]["fecha_default_est"] == REPORTE
    assert dev["recortado"]["fecha_default_recortada"] is True
    assert dev["justo_en_reporte"]["fecha_default_est"] == REPORTE
    assert dev["justo_en_reporte"]["fecha_default_recortada"] is False
    assert dev["pagado"]["fecha_default_recortada"] is False


def test_cohorte_resuelta(dev):
    assert dev["vence_en_reporte"]["cohorte_resuelta"] is True
    assert dev["vence_despues"]["cohorte_resuelta"] is False
    assert dev["nunca_pago"]["cohorte_resuelta"] is False  # 60 meses: vence en 2021


def test_default_12m(dev):
    assert dev["default_temprano"]["default_12m"] is True  # MOB 12 entra
    assert dev["default_mob13"]["default_12m"] is False
    assert dev["pagado"]["default_12m"] is False
    assert dev["doce_meses_justos"]["default_12m"] is False  # en mora, sin default
    # Sin 12 meses observados el target no está definido, aunque ya haya default.
    assert dev["once_meses"]["es_default"] is True
    assert dev["once_meses"]["default_12m"] is None


def test_stage_3_incluye_mora_31_120():
    con = duckdb.connect()
    r = dict(con.execute(
        f"SELECT loan_status_base, {K.sql_es_stage_3()} FROM (VALUES ('Late (31-120 days)'), "
        "('Default'), ('Late (16-30 days)'), ('Current')) t(loan_status_base)"
    ).fetchall())
    assert r == {"Late (31-120 days)": True, "Default": True,
                 "Late (16-30 days)": False, "Current": False}
