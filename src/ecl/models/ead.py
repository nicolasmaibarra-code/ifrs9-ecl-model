"""EAD: exposición mes a mes de la cartera viva a la fecha de reporte.

Son préstamos a plazo, sin línea disponible: no hay factor de conversión (CCF) y la
exposición futura es el saldo de capital, que baja con el sistema francés.

1. ``guardar_prestamos``: un registro por préstamo vivo con saldo, cuota, tasa y meses
   remanentes. Los de saldo 0 se marcan y quedan fuera de la EAD.
2. ``saldo``: saldo de capital después de ``t`` cuotas, partiendo del saldo a la fecha de reporte.
3. ``perfil``: EAD de cada mes futuro de un préstamo.
4. ``guardar_perfil``: lo mismo para toda la cartera, en DuckDB y directo a Parquet.

**El prepago total no ajusta la EAD.** Ya está en la PD lifetime como riesgo competidor: la PD
marginal del mes ``t`` es la probabilidad de llegar a ``t`` sin haber caído ni cancelado, y caer
ahí. Si se prepagó, ese mes no aporta PD. Bajar además la EAD contaría el prepago dos veces.

**Cuotas impagas (decisión de Nico, 21/12/2026).** El default se fecha 5 meses después del
último pago, así que quien cae en el mes ``t`` ya dejó de pagar 4 cuotas y debe más que lo que
dice el cronograma. La LGD se midió sobre esa deuda. Por eso el caso base, la columna ``ead``
que consume la ECL, tiene 4 cuotas impagas. ``ead_cronograma`` supone que se pagan todas y
queda como sensibilidad.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED
from ecl.data.cohortes import LOANS_DEV_PARQUET, MESES_HASTA_DEFAULT, obtener_fecha_reporte

PRESTAMOS_EAD_PARQUET = DATA_PROCESSED / "ead_prestamos.parquet"
PERFIL_EAD_PARQUET = DATA_PROCESSED / "ead_perfil.parquet"

# Cuotas vencidas al momento del default, sin contar la del propio mes. Es el caso base.
CUOTAS_IMPAGAS = MESES_HASTA_DEFAULT - 1


# ----------------------------------------------------------------------------- fórmulas


def cuota_francesa(capital, tasa_mensual, plazo) -> np.ndarray:
    """Cuota constante que cancela ``capital`` en ``plazo`` meses."""
    c, r, n = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (capital, tasa_mensual, plazo)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r == 0, c / n, c * r / (1 - (1 + r) ** -n))


def saldo(saldo_inicial, tasa_mensual, cuota, t, adelanto: float = 0.0) -> np.ndarray:
    """Saldo de capital después de ``t`` cuotas, nunca negativo.

    ``adelanto`` es la proporción del saldo que se amortiza de más cada mes (prepago
    parcial). La recursión ``S_t = (S_{t-1}(1 + r) - cuota)(1 - adelanto)`` tiene forma cerrada:
    ``S_0 g^t - cuota (1 - adelanto)(g^t - 1)/(g - 1)``, con ``g = (1 + r)(1 - adelanto)``.
    """
    s0, r, c, t = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (saldo_inicial, tasa_mensual, cuota, t)))
    g = (1 + r) * (1 - adelanto)
    gt = g**t
    with np.errstate(divide="ignore", invalid="ignore"):
        suma = np.where(np.isclose(g, 1, atol=1e-12), t, (gt - 1) / (g - 1))
    s = s0 * gt - c * (1 - adelanto) * suma
    # Menos de un centavo es redondeo de la cuota
    return np.where(s < 0.01, 0.0, s)


def perfil(saldo_inicial: float, tasa_mensual: float, cuota: float, meses: int, cuotas_impagas: int = CUOTAS_IMPAGAS,
           interes_devengado: bool = False, adelanto: float = 0.0) -> np.ndarray:
    """EAD de los meses futuros ``1..meses`` de un préstamo.

    ``EAD_t`` es el saldo después de ``t - 1 - k`` cuotas, con ``k = cuotas_impagas``: el saldo
    actual en los primeros ``k + 1`` meses. Con ``cuotas_impagas=0`` es el cronograma puro, el
    saldo al inicio del mes ``t``. ``interes_devengado`` suma un mes de intereses.
    """
    pagadas = np.maximum(np.arange(meses) - cuotas_impagas, 0)
    s = saldo(saldo_inicial, tasa_mensual, cuota, pagadas, adelanto)
    return s * (1 + tasa_mensual) if interes_devengado else s


# ------------------------------------------------------------------------------ cartera


def sql_prestamos(origen: Path | str, fecha_reporte: date) -> str:
    """Préstamos vivos con los datos para proyectar el saldo.

    ``remanente`` es el plazo menos los meses desde la originación, con mínimo 1 (los que
    pasaron el vencimiento con saldo quedan expuestos un mes). ``cuotas_pagadas`` son las que
    corresponden hasta el último pago. La cuota se recalcula solo si falta o no cubre el interés.
    """
    ruta = str(origen).replace("'", "''")
    return f"""
        WITH v AS (
            SELECT id, issue_d, CAST(term AS INTEGER) AS plazo, loan_status_base AS estado, funded_amnt,
                   int_rate / 1200 AS tasa, installment, out_prncp,
                   CAST(DATE_DIFF('month', issue_d, DATE '{fecha_reporte}') AS INTEGER) AS mob,
                   CAST(DATE_DIFF('month', issue_d, COALESCE(last_pymnt_d, issue_d)) AS INTEGER) AS cuotas_pagadas
            FROM read_parquet('{ruta}') WHERE es_vivo
        ), w AS (
            SELECT *, GREATEST(plazo - mob, 1) AS remanente, out_prncp <= 0 AS saldo_cero, mob >= plazo AS vencido FROM v
        )
        SELECT * EXCLUDE (installment), installment IS NULL OR installment <= out_prncp * tasa AS cuota_recalculada,
               CASE WHEN installment > out_prncp * tasa THEN installment
                    WHEN tasa = 0 THEN out_prncp / remanente
                    ELSE out_prncp * tasa / (1 - POW(1 + tasa, -remanente)) END AS cuota
        FROM w
    """


def guardar_prestamos(con: duckdb.DuckDBPyConnection, origen: Path | str = LOANS_DEV_PARQUET,
                      destino: Path | str = PRESTAMOS_EAD_PARQUET) -> Path:
    """Guarda los préstamos vivos, incluidos los de saldo 0 con ``saldo_cero = TRUE``."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    salida = str(destino).replace("'", "''")
    con.execute(f"COPY ({sql_prestamos(origen, obtener_fecha_reporte(con, origen))}) TO '{salida}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return destino


def sql_saldo(t: str, adelanto: float = 0.0) -> str:
    """Expresión SQL de ``saldo`` después de ``t`` cuotas, con las columnas de ``guardar_prestamos``."""
    queda = repr(float(1 - adelanto))  # float: numpy escribiría "np.float64(...)" en el SQL
    g = f"((1 + tasa) * {queda})"
    suma = f"(CASE WHEN ABS({g} - 1) < 1e-12 THEN {t} ELSE (POW({g}, {t}) - 1) / ({g} - 1) END)"
    s = f"(out_prncp * POW({g}, {t}) - cuota * {queda} * {suma})"
    return f"(CASE WHEN {s} < 0.01 THEN 0 ELSE {s} END)"


def sql_perfil(prestamos: Path | str = PRESTAMOS_EAD_PARQUET, adelanto: float = 0.0,
               cuotas_impagas: int = CUOTAS_IMPAGAS) -> str:
    """Una fila por préstamo con saldo y mes futuro ``t``, hasta el plazo remanente.

    ``ead`` es el caso base: el saldo si el default llega después de ``cuotas_impagas`` cuotas
    sin pagar. ``ead_cronograma`` es el saldo con todas las cuotas pagas (sensibilidad), nunca
    mayor. Los meses con ``ead`` 0 (el préstamo se canceló antes del plazo) no se incluyen.
    """
    ruta = str(prestamos).replace("'", "''")
    return f"""
        SELECT * FROM (
            SELECT id, CAST(m.t AS SMALLINT) AS t, CAST(mob + m.t AS SMALLINT) AS mob,
                   CAST({sql_saldo(f"GREATEST(m.t - 1 - {cuotas_impagas}, 0)", adelanto)} AS FLOAT) AS ead,
                   CAST({sql_saldo("(m.t - 1)", adelanto)} AS FLOAT) AS ead_cronograma
            FROM read_parquet('{ruta}') p JOIN range(1, 61) m(t) ON m.t <= p.remanente
            WHERE NOT saldo_cero
        ) WHERE ead > 0
    """


def guardar_perfil(con: duckdb.DuckDBPyConnection, prestamos: Path | str = PRESTAMOS_EAD_PARQUET,
                   destino: Path | str = PERFIL_EAD_PARQUET) -> Path:
    """Escribe el perfil de toda la cartera sin pasarlo por pandas."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    salida = str(destino).replace("'", "''")
    con.execute(f"COPY ({sql_perfil(prestamos)}) TO '{salida}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return destino


# ----------------------------------------------------------------------- prepago parcial


def tasa_adelanto(cuotas_pagadas, contractual, real) -> float:
    """Proporción mensual del saldo que se amortiza de más.

    Resuelve ``Σ real = Σ contractual · (1 - c)^cuotas``. Negativa si la cartera está atrasada.
    """
    from scipy.optimize import brentq

    k, e, o = (np.asarray(x, dtype=float) for x in (cuotas_pagadas, contractual, real))
    return float(brentq(lambda c: (e * (1 - c) ** k).sum() - o.sum(), -0.5, 0.9, xtol=1e-12))


def saldo_esperado(prestamos: pd.DataFrame) -> np.ndarray:
    """Saldo del cronograma original a la cantidad de cuotas que corresponden al último pago."""
    p = prestamos
    cuota = cuota_francesa(p.funded_amnt, p.tasa, p.plazo)
    return saldo(p.funded_amnt, p.tasa, cuota, np.minimum(p.cuotas_pagadas, p.plazo))
