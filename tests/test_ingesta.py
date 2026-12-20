"""Tests de la ingesta con un CSV sintético que imita el formato de Lending Club."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import duckdb
import pytest

from ecl.data import columns as C
from ecl.data.build_parquet import construir_parquet
from ecl.data.download import localizar_aceptados

ENCABEZADO = [
    "id", "member_id", "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "emp_title", "emp_length", "home_ownership", "annual_inc",
    "issue_d", "loan_status", "url", "desc", "purpose", "revol_util", "earliest_cr_line",
    "last_pymnt_d", "recoveries", "collection_recovery_fee", "total_rec_prncp",
    "last_fico_range_high", "hardship_flag",
]

FILAS = [
    ["1077501", "", "5000", "5000", " 36 months", "10.65", "162.87", "B", "B2", "Analista",
     "10+ years", "RENT", "24000", "Dec-2011", "Fully Paid", "https://x", "Texto\ncon salto",
     "credit_card", "83.7%", "Jan-1985", "Jan-2015", "0", "0", "5000", "744", "N"],
    ["1077430", "", "2500", "2500", " 60 months", "15.27", "59.83", "C", "C4", "",
     "< 1 year", "RENT", "30000", "Dec-2011", "Charged Off", "https://x", "",
     "car", "9.4", "Apr-1999", "Apr-2013", "117.08", "1.11", "456.46", "499", "N"],
    ["1077175", "", "2400", "2400", " 36 months", "15.96", "84.33", "C", "C5", "",
     "n/a", "RENT", "12252", "Nov-2007",
     "Does not meet the credit policy. Status:Fully Paid", "https://x", "",
     "small_business", "98.5", "Nov-2001", "Jun-2014", "0", "0", "2400", "719", "N"],
    # Como en el archivo real, las filas de totales tienen un solo campo.
    ["Total amount funded in policy code 1: 1000000"],
    ["Total amount funded in policy code 2: 50000"],
]


@pytest.fixture()
def csv_sintetico(tmp_path: Path) -> Path:
    ruta = tmp_path / "accepted_2007_to_2018Q4.csv.gz"
    with gzip.open(ruta, "wt", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(ENCABEZADO)
        w.writerows(FILAS)
    return ruta


def test_diccionario_sin_roles_duplicados():
    todas = C.ORIGINACION + C.COMPORTAMIENTO + C.RESULTADO
    assert len(todas) == len(set(todas))
    assert C.CLAVE not in todas


def test_variables_post_originacion_fuera_de_originacion():
    post = {"total_pymnt", "recoveries", "last_fico_range_high", "out_prncp", "loan_status",
            "last_pymnt_d", "hardship_flag", "debt_settlement_flag"}
    assert post.isdisjoint(C.ORIGINACION)


def test_localizar_aceptados(csv_sintetico: Path):
    assert localizar_aceptados(csv_sintetico.parent) == csv_sintetico


def test_construir_parquet(csv_sintetico: Path, tmp_path: Path):
    destino = tmp_path / "loans.parquet"
    reporte = tmp_path / "schema_check.csv"
    r = construir_parquet(csv_sintetico, destino, reporte)

    # Las dos filas de totales se descartan.
    assert r.filas == 3
    # Esquema estable: todas las columnas del diccionario más las dos derivadas.
    assert r.columnas == len(C.columnas_a_cargar()) + 2
    assert "fico_range_low" in r.faltantes
    assert {"url", "desc", "member_id", "emp_title"} <= set(r.sobrantes)

    df = duckdb.sql(f"SELECT * FROM '{destino}' ORDER BY id").df()
    fila = df.set_index("id")

    assert fila.loc["1077501", "term"] == 36
    assert fila.loc["1077430", "term"] == 60
    assert fila.loc["1077501", "emp_length"] == 10
    assert fila.loc["1077430", "emp_length"] == 0
    assert str(fila.loc["1077175", "emp_length"]) in ("<NA>", "nan", "None")
    assert fila.loc["1077501", "revol_util"] == pytest.approx(83.7)
    assert fila.loc["1077430", "int_rate"] == pytest.approx(15.27)
    assert str(fila.loc["1077501", "issue_d"])[:10] == "2011-12-01"
    assert str(fila.loc["1077430", "last_pymnt_d"])[:10] == "2013-04-01"
    assert fila.loc["1077430", "recoveries"] == pytest.approx(117.08)

    assert bool(fila.loc["1077175", "no_cumple_politica"]) is True
    assert fila.loc["1077175", "loan_status_base"] == "Fully Paid"
    assert bool(fila.loc["1077430", "no_cumple_politica"]) is False
    assert fila.loc["1077430", "loan_status_base"] == "Charged Off"

    tipos = dict(duckdb.sql(f"DESCRIBE SELECT * FROM '{destino}'").fetchall()[i][:2]
                 for i in range(r.columnas))
    assert tipos["issue_d"] == "DATE"
    assert tipos["fico_range_low"] == "DOUBLE"  # faltante, creada en NULL con su tipo
    assert tipos["grade"] == "VARCHAR"

    rep = duckdb.sql(f"SELECT * FROM read_csv('{reporte}')").df().set_index("columna")
    assert rep.loc["recoveries", "rol"] == "resultado"
    assert bool(rep.loc["url", "se_carga"]) is False
