"""Tests livianos del pipeline: orden de los pasos, registro y el primer paso con el CSV sintético.

El resto de los pasos necesita el dataset real (binning, splines de los hazards, satélite), así
que acá se reemplazan por funciones de prueba para verificar solo la orquestación.
"""

from __future__ import annotations

import logging

import duckdb
import pytest

from ecl import pipeline as P
from ecl.data.build_parquet import construir_parquet
from test_ingesta import csv_sintetico  # noqa: F401  (fixture)


@pytest.fixture()
def loans(tmp_path, csv_sintetico):  # noqa: F811
    destino = tmp_path / "interim" / "loans.parquet"
    construir_parquet(csv_sintetico, destino, reporte=None)
    return destino


def test_pasos_a_correr():
    assert P.pasos_a_correr() == list(P.PASOS)
    assert P.pasos_a_correr("staging") == ["staging", "forward_looking", "ecl"]
    assert P.pasos_a_correr("lgd", "ead") == ["lgd", "ead"]
    with pytest.raises(ValueError):
        P.pasos_a_correr("ecl", "pd_12m")
    with pytest.raises(ValueError):
        P.pasos_a_correr("inexistente")


def test_rutas(tmp_path):
    r = P.Rutas(tmp_path / "salida")
    assert r.ecl_prestamo == tmp_path / "salida" / "ecl_prestamo.parquet"
    assert r.pd12m_pit.name == "pd12m_modelo_pit.json"
    with pytest.raises(AttributeError):
        _ = r.no_existe


def test_orden_y_registro(tmp_path, loans, caplog):
    llamados = []

    def falso(nombre):
        def f(con, rutas):
            assert isinstance(con, duckdb.DuckDBPyConnection) and rutas.salida == tmp_path / "salida"
            llamados.append(nombre)
            return {"paso": nombre}
        return f

    with caplog.at_level(logging.INFO, logger="ecl.pipeline"):
        t = P.correr(P.Rutas(tmp_path / "salida", loans), funciones={p: falso(p) for p in P.PASOS})
    assert llamados == list(P.PASOS)
    assert list(t.paso) == list(P.PASOS) and (t.segundos >= 0).all()
    assert sum("listo en" in m for m in caplog.messages) == len(P.PASOS)


def test_sin_ingesta(tmp_path):
    with pytest.raises(FileNotFoundError):
        P.correr(P.Rutas(tmp_path, tmp_path / "no_existe.parquet"), hasta="desarrollo")


def test_paso_desarrollo_con_csv_sintetico(tmp_path, loans):
    r = P.Rutas(tmp_path / "salida", loans)
    t = P.correr(r, hasta="desarrollo")
    assert r.loans_dev.exists()
    n = duckdb.sql(f"SELECT COUNT(*) FROM read_parquet('{r.loans_dev.as_posix()}')").fetchall()[0][0]
    assert t.resumen.iloc[0]["prestamos"] == n
    # La ingesta tiene 3 préstamos; el de 2007 no cumple la política y queda fuera del desarrollo.
    assert 0 < n <= 3
