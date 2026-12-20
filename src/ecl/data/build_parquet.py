"""Conversión del CSV de Lending Club a Parquet tipado con DuckDB.

El CSV completo pesa más de 1 GB y tiene más de 150 columnas. Cargarlo entero
con pandas en Colab gratis suele agotar la RAM. DuckDB lo lee en streaming,
selecciona solo las columnas con rol asignado en ``ecl.data.columns``, tipa
cada una y escribe un Parquet comprimido que después se lee en segundos.

Pasos:

1. Leer todo como texto (``all_varchar``) para que una fila rara no rompa la
   inferencia de tipos.
2. Comparar el encabezado real contra el diccionario y guardar un reporte con
   las columnas faltantes y las que sobran. Las faltantes se crean en NULL para
   que el esquema de salida sea siempre el mismo.
3. Tipar: fechas ``Mon-YYYY`` a DATE, porcentajes y numéricos a DOUBLE, plazo y
   antigüedad laboral a entero, categóricas a VARCHAR sin espacios.
4. Descartar las filas de totales que trae el final del CSV (no tienen monto).
5. Agregar dos columnas derivadas del estado: ``no_cumple_politica`` y
   ``loan_status_base`` (el estado sin el prefijo "Does not meet the credit
   policy. Status:").

Uso::

    python -m ecl.data.build_parquet                 # descarga y convierte
    python -m ecl.data.build_parquet --csv ruta.csv  # usa un CSV ya descargado
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import duckdb

from ecl.config import LOANS_PARQUET, SCHEMA_REPORT
from ecl.data.columns import (
    CATEGORICAS,
    CLAVE,
    FECHAS,
    columnas_a_cargar,
    rol_de,
)

PREFIJO_POLITICA = "Does not meet the credit policy. Status:"


@dataclass(frozen=True)
class ResultadoIngesta:
    parquet: Path
    filas: int
    columnas: int
    faltantes: list[str]
    sobrantes: list[str]


def _q(col: str) -> str:
    """Cita un identificador para SQL."""
    return '"' + col.replace('"', '""') + '"'


def _tipo_salida(col: str) -> str:
    if col == CLAVE or col in CATEGORICAS:
        return "VARCHAR"
    if col in FECHAS:
        return "DATE"
    if col in ("term", "emp_length"):
        return "SMALLINT"
    return "DOUBLE"


def expresion(col: str) -> str:
    """Expresión SQL que convierte la columna de texto a su tipo final."""
    c = _q(col)
    if col == CLAVE:
        return f"TRIM({c}) AS {c}"
    if col in FECHAS:
        return f"CAST(TRY_STRPTIME(TRIM({c}), '%b-%Y') AS DATE) AS {c}"
    if col in CATEGORICAS:
        return f"NULLIF(TRIM({c}), '') AS {c}"
    if col == "term":
        # " 36 months" -> 36
        return f"TRY_CAST(NULLIF(REGEXP_EXTRACT({c}, '(\\d+)', 1), '') AS SMALLINT) AS {c}"
    if col == "emp_length":
        # "< 1 year" -> 0, "10+ years" -> 10, "n/a" -> NULL
        return (
            f"CASE WHEN TRIM({c}) LIKE '<%' THEN CAST(0 AS SMALLINT) "
            f"ELSE TRY_CAST(NULLIF(REGEXP_EXTRACT({c}, '(\\d+)', 1), '') AS SMALLINT) END AS {c}"
        )
    if col in ("int_rate", "revol_util"):
        # Según la versión del archivo vienen como "13.56" o "13.56%".
        return f"TRY_CAST(NULLIF(REPLACE(TRIM({c}), '%', ''), '') AS DOUBLE) AS {c}"
    return f"TRY_CAST(NULLIF(TRIM({c}), '') AS DOUBLE) AS {c}"


def _encabezado(con: duckdb.DuckDBPyConnection, fuente: str) -> list[str]:
    filas = con.execute(f"DESCRIBE SELECT * FROM {fuente}").fetchall()
    return [f[0] for f in filas]


def _fuente_csv(csv: Path) -> str:
    # null_padding: las filas de totales del final tienen un solo campo.
    # parallel = false: DuckDB no admite null_padding con saltos de línea dentro
    # de comillas (la columna desc los tiene) en el lector paralelo. Con .csv.gz
    # la descompresión ya es secuencial, así que el costo es bajo.
    ruta = str(csv).replace("'", "''")
    return (
        f"read_csv('{ruta}', header = true, all_varchar = true, "
        "quote = '\"', escape = '\"', null_padding = true, parallel = false, "
        "max_line_size = 10000000)"
    )


def construir_parquet(
    csv: Path,
    destino: Path = LOANS_PARQUET,
    reporte: Path | None = SCHEMA_REPORT,
    memory_limit: str | None = None,
) -> ResultadoIngesta:
    """Convierte el CSV de aceptados a Parquet tipado y devuelve un resumen."""
    csv, destino = Path(csv), Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    # Sin esto DuckDB acumula filas en memoria para respetar el orden del CSV y,
    # con 7 GB de RAM, el COPY del archivo completo falla por falta de memoria.
    # El orden no importa: cada préstamo tiene un id único.
    con.execute("SET preserve_insertion_order = false")
    if memory_limit:
        con.execute(f"SET memory_limit = '{memory_limit}'")

    fuente = _fuente_csv(csv)
    presentes = _encabezado(con, fuente)
    esperadas = columnas_a_cargar()
    faltantes = [c for c in esperadas if c not in presentes]
    sobrantes = [c for c in presentes if c not in esperadas]

    if reporte is not None:
        _escribir_reporte(con, Path(reporte), esperadas, presentes)

    selects = []
    for col in esperadas:
        if col in faltantes:
            selects.append(f"CAST(NULL AS {_tipo_salida(col)}) AS {_q(col)}")
        else:
            selects.append(expresion(col))

    status = _q("loan_status")
    derivadas = (
        f"starts_with(loan_status, '{PREFIJO_POLITICA}') AS no_cumple_politica, "
        f"TRIM(REPLACE(loan_status, '{PREFIJO_POLITICA}', '')) AS loan_status_base"
    )

    destino_sql = str(destino).replace("'", "''")
    con.execute(
        f"""
        COPY (
            WITH tipado AS (
                SELECT {", ".join(selects)}
                FROM {fuente}
            )
            SELECT *, {derivadas}
            FROM tipado
            -- Las últimas filas del CSV son totales ("Total amount funded in
            -- policy code 1: ...") y no tienen monto de préstamo.
            WHERE loan_amnt IS NOT NULL AND {status} IS NOT NULL
        ) TO '{destino_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    filas, columnas = con.execute(
        f"SELECT COUNT(*), (SELECT COUNT(*) FROM (DESCRIBE SELECT * FROM '{destino_sql}')) "
        f"FROM '{destino_sql}'"
    ).fetchone()
    con.close()
    return ResultadoIngesta(destino, int(filas), int(columnas), faltantes, sobrantes)


def _escribir_reporte(
    con: duckdb.DuckDBPyConnection, reporte: Path, esperadas: list[str], presentes: list[str]
) -> None:
    reporte.parent.mkdir(parents=True, exist_ok=True)
    filas = [(c, rol_de(c), c in presentes, c in esperadas) for c in esperadas]
    filas += [(c, rol_de(c), True, False) for c in presentes if c not in esperadas]
    con.execute(
        "CREATE OR REPLACE TEMP TABLE schema_check "
        "(columna VARCHAR, rol VARCHAR, en_csv BOOLEAN, se_carga BOOLEAN)"
    )
    con.executemany("INSERT INTO schema_check VALUES (?, ?, ?, ?)", filas)
    ruta = str(reporte).replace("'", "''")
    con.execute(f"COPY schema_check TO '{ruta}' (HEADER, DELIMITER ',')")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="CSV ya descargado (si no, se descarga de Kaggle)")
    parser.add_argument("--destino", type=Path, default=LOANS_PARQUET)
    parser.add_argument("--memory-limit", default=None, help="Por ejemplo 6GB en Colab gratis")
    args = parser.parse_args(argv)

    csv = args.csv
    if csv is None:
        from ecl.data.download import descargar

        csv = descargar()

    r = construir_parquet(csv, args.destino, memory_limit=args.memory_limit)
    print(f"Parquet: {r.parquet} ({r.filas:,} filas, {r.columnas} columnas)")
    if r.faltantes:
        print(f"Columnas del diccionario que no están en el CSV (quedan en NULL): {r.faltantes}")
    print(f"Columnas del CSV que no se cargan: {len(r.sobrantes)}")


if __name__ == "__main__":
    main()
