"""Rutas y parámetros globales del proyecto."""

from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(os.environ.get("ECL_ROOT", Path(__file__).resolve().parents[2]))

DATA_RAW = RAIZ / "data" / "raw"
DATA_INTERIM = RAIZ / "data" / "interim"
DATA_PROCESSED = RAIZ / "data" / "processed"
REPORTS = RAIZ / "reports"

# Dataset de Kaggle: Lending Club, préstamos aceptados 2007 a 2018Q4.
KAGGLE_HANDLE = "wordsforthewise/lending-club"
PATRON_ACEPTADOS = "accepted_2007_to_2018Q4.csv*"

LOANS_PARQUET = DATA_INTERIM / "loans.parquet"
SCHEMA_REPORT = REPORTS / "schema_check.csv"
