"""Definición de default, fecha de default estimada y cohortes.

El dataset es una foto a una fecha, sin historia mensual de pagos. Este módulo
concentra los supuestos que reemplazan a esa historia, para que los notebooks y
las etapas siguientes usen siempre las mismas definiciones:

- **Default para desarrollo**: ``loan_status_base`` en ``Charged Off`` o
  ``Default``.
- **Fecha de default estimada**: ``last_pymnt_d`` + 5 meses (la próxima cuota más
  unos 120 días de mora, que es cuando Lending Club da de baja el préstamo). Si
  nunca hubo un pago, ``issue_d`` + 5 meses. Nunca posterior a la fecha de reporte:
  el estado ya se observó en esa fecha, así que el default ocurrió a más tardar ahí.
- **Cohorte resuelta**: ``issue_d`` + ``term`` meses <= fecha de reporte.
- **Default a 12 meses**: default con fecha estimada hasta 12 meses después de
  ``issue_d``, definido solo para préstamos con 12 meses observados.

Las funciones ``sql_*`` devuelven expresiones de DuckDB: los cálculos corren
sobre el Parquet sin cargarlo en memoria.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from ecl.config import DATA_PROCESSED, LOANS_PARQUET

LOANS_DEV_PARQUET = DATA_PROCESSED / "loans_dev.parquet"

ESTADOS_DEFAULT = ("Charged Off", "Default")
ESTADOS_VIVOS = ("Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)")
ESTADOS_STAGE_3 = ("Late (31-120 days)", "Default")

# Un mes hasta la próxima cuota más cuatro de mora (~120 días).
MESES_HASTA_DEFAULT = 5
HORIZONTE_12M = 12


def _lista(valores: tuple[str, ...]) -> str:
    return "(" + ", ".join(f"'{v}'" for v in valores) + ")"


def _fecha(f: date) -> str:
    return f"DATE '{f:%Y-%m-%d}'"


def sql_es_default() -> str:
    """Default para desarrollo."""
    return f"(loan_status_base IN {_lista(ESTADOS_DEFAULT)})"


def sql_es_vivo() -> str:
    """Préstamo sin estado final a la fecha de reporte."""
    return f"(loan_status_base IN {_lista(ESTADOS_VIVOS)})"


def sql_es_stage_3() -> str:
    """Stage 3 a la fecha de reporte (es más amplio que el default de desarrollo)."""
    return f"(loan_status_base IN {_lista(ESTADOS_STAGE_3)})"


def sql_fecha_default_sin_recorte() -> str:
    """Último pago (o emisión, si nunca pagó) + 5 meses. NULL si no hay default."""
    return (
        f"(CASE WHEN {sql_es_default()} THEN "
        f"CAST(COALESCE(last_pymnt_d, issue_d) + INTERVAL {MESES_HASTA_DEFAULT} MONTH AS DATE) END)"
    )


def sql_fecha_default(fecha_reporte: date) -> str:
    """Fecha de default estimada, recortada a la fecha de reporte."""
    # LEAST ignora los NULL en DuckDB: sin el CASE, los no default tomarían la
    # fecha de reporte como fecha de default.
    return (
        f"(CASE WHEN {sql_es_default()} THEN "
        f"LEAST({sql_fecha_default_sin_recorte()}, {_fecha(fecha_reporte)}) END)"
    )


def sql_mob_default(fecha_reporte: date) -> str:
    """Meses en libros (MOB) al default."""
    return f"DATE_DIFF('month', issue_d, {sql_fecha_default(fecha_reporte)})"


def sql_cohorte_resuelta(fecha_reporte: date) -> str:
    """El plazo contractual ya venció a la fecha de reporte."""
    return f"(issue_d + to_months(CAST(term AS INTEGER)) <= {_fecha(fecha_reporte)})"


def sql_observado(fecha_reporte: date, meses: int = HORIZONTE_12M) -> str:
    """El préstamo tiene al menos ``meses`` meses observados desde la emisión."""
    return f"(issue_d + INTERVAL {int(meses)} MONTH <= {_fecha(fecha_reporte)})"


def sql_default_12m(fecha_reporte: date) -> str:
    """Target de la PD 12m. NULL si el préstamo no tiene 12 meses observados."""
    return (
        f"(CASE WHEN {sql_observado(fecha_reporte)} THEN "
        f"COALESCE({sql_mob_default(fecha_reporte)} <= {HORIZONTE_12M}, FALSE) END)"
    )


def obtener_fecha_reporte(con: duckdb.DuckDBPyConnection, origen: Path | str = LOANS_PARQUET) -> date:
    """Fecha de la foto: el último mes con pagos registrados."""
    return con.execute(f"SELECT MAX(last_pymnt_d) FROM {_tabla(origen)}").fetchone()[0]


def _tabla(origen: Path | str) -> str:
    ruta = str(origen).replace("'", "''")
    return f"read_parquet('{ruta}')"


def sql_prestamos_dev(origen: Path | str, fecha_reporte: date) -> str:
    """Consulta con los préstamos de desarrollo, sus flags y la fecha de default.

    Excluye las excepciones de política (``no_cumple_politica``), originadas con
    criterios que no son los de la cartera. Incluye cohortes no resueltas: cada
    análisis filtra con ``cohorte_resuelta`` u ``observado_12m``.
    """
    return f"""
        SELECT *,
            CAST(YEAR(issue_d) AS INTEGER) AS cosecha,
            {sql_es_default()} AS es_default,
            {sql_es_vivo()} AS es_vivo,
            {sql_fecha_default(fecha_reporte)} AS fecha_default_est,
            COALESCE({sql_fecha_default_sin_recorte()} > {_fecha(fecha_reporte)}, FALSE)
                AS fecha_default_recortada,
            {sql_mob_default(fecha_reporte)} AS mob_default,
            {sql_cohorte_resuelta(fecha_reporte)} AS cohorte_resuelta,
            {sql_observado(fecha_reporte)} AS observado_12m,
            {sql_default_12m(fecha_reporte)} AS default_12m
        FROM {_tabla(origen)}
        WHERE NOT no_cumple_politica
    """


def guardar_prestamos_dev(
    con: duckdb.DuckDBPyConnection,
    origen: Path | str = LOANS_PARQUET,
    destino: Path | str = LOANS_DEV_PARQUET,
    fecha_reporte: date | None = None,
) -> int:
    """Escribe el Parquet de desarrollo y devuelve la cantidad de préstamos."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    f = fecha_reporte or obtener_fecha_reporte(con, origen)
    ruta = str(destino).replace("'", "''")
    con.execute(
        f"COPY ({sql_prestamos_dev(origen, f)}) TO '{ruta}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    return con.execute(f"SELECT COUNT(*) FROM {_tabla(destino)}").fetchone()[0]
