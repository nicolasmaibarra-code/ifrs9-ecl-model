"""Asignación de stages y aumento significativo del riesgo de crédito (SICR).

Reglas, en orden de prioridad:

- **Stage 3**: Late (31-120 days) o Default.
- **Stage 2**: SICR cuantitativo, más de 30 días de mora (backstop, IFRS 9 5.5.11), plan de
  pagos especial (*hardship*) activo o mora de 16 a 30 días.
- **Stage 1**: el resto.

**SICR cuantitativo** (decisión de Nico, 21/12/2026): la PD lifetime anualizada actual es al
menos 2 veces la de originación **y** sube 0,5 puntos o más.

**Misma base de comparación.** Las dos PD cubren los mismos meses futuros: los que le quedan al
préstamo, a su antigüedad actual. La de originación usa el riesgo estimado al otorgar y la
actual, el de hoy. Así el cociente no se mueve solo porque el préstamo envejeció.

**Riesgo actual.** Lo único que se conoce de cada deudor después de originar es su FICO actual.
Hay tres formas de llevarlo a la PD:

- ``reemplazo``: poner el FICO actual en el modelo de originación.
- ``delta_originacion`` y ``delta_mora``: desplazar los hazards de default en log-odds según
  cuánto cambió el FICO, con una pendiente estimada al originar o con la mora temprana.

**Decisiones de Nico (22/12/2026):**

- El stage final (columnas ``stage``, ``motivo`` y ``pd_actual``) usa ``delta_mora``. Su límite es
  que la pendiente se calibró con mora de 1 a 30 días, no con default. Los otros dos métodos
  quedan como sensibilidad.
- Los préstamos con 16 a 30 días de mora van completos a Stage 2 (``ESTADOS_STAGE_2``). Su tasa
  aproximada de incobrables es de 78 %, muy por encima de su PD. Grace (1 a 15 días) sigue la
  regla general.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED
from ecl.data.cohortes import ESTADOS_STAGE_3, LOANS_DEV_PARQUET, obtener_fecha_reporte
from ecl.models import pd_lifetime as L
from ecl.models.pd_12m import ModeloPD, desplazar_pd

STAGING_PARQUET = DATA_PROCESSED / "staging.parquet"

RATIO_SICR = 2.0
PISO_SICR = 0.005
DIAS_BACKSTOP = 30
METODOS = ("reemplazo", "delta_originacion", "delta_mora")
METODO_FINAL = "delta_mora"

# Días de mora mínimos de cada estado: el dataset trae el tramo, no los días.
DIAS_MORA_MINIMOS = {"Current": 0, "In Grace Period": 1, "Late (16-30 days)": 16, "Late (31-120 days)": 31, "Default": 121}
MORA_TEMPRANA = ("In Grace Period", "Late (16-30 days)")
# Estados que van completos a Stage 2, aunque no cumplan el SICR.
ESTADOS_STAGE_2 = ("Late (16-30 days)",)

_GRILLA = np.arange(-80, 81) / 10  # desplazamientos en log-odds


# ------------------------------------------------------------------------- cartera


def sql_cartera(origen: Path | str, eventos: Path | str, fecha_reporte) -> str:
    """Préstamos con saldo a la fecha de reporte: los vivos y los que están en Default.

    ``edad`` es la antigüedad con tope en ``plazo - 1``: los que pasaron el vencimiento con
    saldo tienen un mes remanente, igual que en la EAD.
    """
    o, e = (str(x).replace("'", "''") for x in (origen, eventos))
    return f"""
        WITH p AS (
            SELECT id, CAST(term AS INTEGER) AS plazo, loan_status_base AS estado, grade, out_prncp,
                   (fico_range_low + fico_range_high) / 2 AS fico_orig, last_fico_range_low, last_fico_range_high,
                   COALESCE(hardship_flag = 'Y', FALSE) OR COALESCE(LOWER(pymnt_plan) = 'y', FALSE) AS hardship_activo,
                   CAST(DATE_DIFF('month', issue_d, DATE '{fecha_reporte}') AS INTEGER) AS mob
            FROM read_parquet('{o}') WHERE (es_vivo OR loan_status_base = 'Default') AND out_prncp > 0
        )
        SELECT p.*, LEAST(mob, plazo - 1) AS edad, plazo - LEAST(mob, plazo - 1) AS remanente, s.pd12, CAST(s.decil AS INTEGER) AS decil
        FROM p JOIN (SELECT id, pd12, decil FROM read_parquet('{e}')) s USING (id)
    """


def cargar_cartera(con: duckdb.DuckDBPyConnection, origen: Path | str = LOANS_DEV_PARQUET,
                   eventos: Path | str = L.EVENTOS_PARQUET) -> pd.DataFrame:
    """Cartera con el FICO actual y su cambio desde la originación (``delta_fico``)."""
    d = con.execute(sql_cartera(origen, eventos, obtener_fecha_reporte(con, origen))).df()
    d["fico_actual"] = fico_actual(d.last_fico_range_low, d.last_fico_range_high)
    # Sin FICO actual no hay evidencia de cambio: queda el de originación.
    d["delta_fico"] = (d.fico_actual - d.fico_orig).fillna(0.0)
    return d.drop(columns=["last_fico_range_low", "last_fico_range_high"])


def fico_actual(bajo, alto) -> np.ndarray:
    """Punto medio del rango. El rango 0-499 es el tramo "menos de 500" y se toma como 499;
    0-0 es sin dato."""
    b, a = np.asarray(bajo, dtype=float), np.asarray(alto, dtype=float)
    return np.where(b > 0, (b + a) / 2, np.where(a > 0, a, np.nan))


# ---------------------------------------------------------------------- PD actual


def anualizar(pd_acumulada, meses) -> np.ndarray:
    """PD anual equivalente: ``1 - (1 - PD)^(12 / meses)``."""
    return 1 - (1 - np.asarray(pd_acumulada, dtype=float)) ** (12 / np.asarray(meses, dtype=float))


def pd_remanente(hazards: pd.DataFrame, plazo: int, decil: int, edad: int, desplazamiento=0.0) -> np.ndarray:
    """PD acumulada desde ``edad`` hasta el plazo, para uno o más desplazamientos.

    ``desplazamiento`` se suma al log-odds del hazard de default de cada mes. Con 0 coincide con
    ``pd_lifetime.pd_condicional_segmento``.
    """
    g = hazards[(hazards.plazo == plazo) & (hazards.decil == decil)].sort_values("t")
    hd, hp = g.hd.to_numpy()[edad:], g.hp.to_numpy()[edad:]
    hd = hd * L.perfil_factor(g.factor.iloc[0], g.factor_lp.iloc[0], len(hd))
    odds = np.exp(np.atleast_1d(desplazamiento))[:, None]
    h = np.minimum(hd * odds / (1 - hd + hd * odds), 1 - hp)
    s = np.cumprod(1 - h - hp, axis=1)
    return (np.c_[np.ones(len(s)), s[:, :-1]] * h).sum(axis=1)


def pd_anualizada(hazards: pd.DataFrame, plazo, decil, edad, desplazamiento=0.0) -> np.ndarray:
    """PD remanente anualizada de cada préstamo.

    Se calcula una vez por combinación de plazo, decil y edad sobre una grilla de
    desplazamientos, y se interpola el log de la PD.
    """
    d = pd.DataFrame({"plazo": np.asarray(plazo), "decil": np.asarray(decil), "edad": np.asarray(edad)})
    x = np.broadcast_to(np.asarray(desplazamiento, dtype=float), len(d))
    if np.abs(x).max(initial=0) > _GRILLA[-1]:
        raise ValueError("Desplazamiento fuera de la grilla")
    out = np.empty(len(d))
    for (n, s, e), i in d.groupby(["plazo", "decil", "edad"]).indices.items():
        p = np.log(np.maximum(pd_remanente(hazards, n, s, e, _GRILLA), 1e-300))
        out[i] = anualizar(np.exp(np.interp(x[i], _GRILLA, p)), n - e)
    return out


def decil_con_fico_actual(cartera: pd.DataFrame, modelo: ModeloPD, cortes) -> pd.DataFrame:
    """PD 12m y decil si se reemplaza el FICO de originación por el actual en el modelo.

    El modelo es aditivo en log-odds, así que alcanza con cambiar el aporte del FICO.
    """
    b, beta = modelo.binnings["fico_medio"], modelo.coeficientes["fico_medio"]
    cambio = beta * (b.transformar(cartera.fico_orig + cartera.delta_fico).astype(float) - b.transformar(cartera.fico_orig))
    p = desplazar_pd(cartera.pd12, cambio)
    decil = np.where(cambio == 0, cartera.decil, np.searchsorted(np.asarray(cortes), p, side="right") + 1)
    return pd.DataFrame({"pd12": p, "decil": decil}, index=cartera.index)


def pendiente_originacion(base: pd.DataFrame, modelo: ModeloPD) -> float:
    """Cambio del log-odds de default a 12 meses por punto de FICO, a igualdad del resto.

    Logística con el resto del modelo fijo (offset) y el FICO lineal, sobre la muestra de
    originación. No usa el FICO posterior, así que no mira el futuro.
    """
    import statsmodels.api as sm

    d = base[base.fico_medio.notna()]
    resto = modelo.log_odds(d) - modelo.coeficientes["fico_medio"] * modelo.binnings["fico_medio"].transformar(d.fico_medio)
    x = sm.add_constant(d.fico_medio.to_numpy(dtype=float) - 700)
    return float(sm.GLM(d.default_12m.to_numpy(dtype=float), x, family=sm.families.Binomial(), offset=resto).fit().params[1])


def pendiente_mora_temprana(cartera: pd.DataFrame) -> float:
    """Cambio del log-odds de estar en mora de 1 a 30 días por punto de cambio en el FICO.

    Controla por la PD de originación. A los bureaus se les informa la mora desde los 30 días, así
    que la caída del FICO de estos préstamos no es consecuencia de su propia mora actual.
    """
    import statsmodels.api as sm

    d = cartera[cartera.estado.isin(("Current", *MORA_TEMPRANA)) & cartera.fico_actual.notna()]
    x = np.column_stack([np.ones(len(d)), np.log(d.pd12 / (1 - d.pd12)), d.delta_fico])
    return float(sm.Logit(d.estado.isin(MORA_TEMPRANA).to_numpy(dtype=float), x).fit(disp=0).params[2])


# -------------------------------------------------------------------------- reglas


def es_sicr(pd_actual, pd_orig, ratio: float = RATIO_SICR, piso: float = PISO_SICR) -> np.ndarray:
    """``actual >= ratio * originación`` y ``actual - originación >= piso`` (bordes incluidos)."""
    a, o = np.asarray(pd_actual, dtype=float), np.asarray(pd_orig, dtype=float)
    tol = 1e-12  # para que el redondeo no deje afuera los casos exactos
    return (a >= ratio * o - tol) & (a - o >= piso - tol)


def asignar_stage(estado, sicr, hardship_activo, estados_stage_2: Iterable[str] = ESTADOS_STAGE_2) -> pd.DataFrame:
    """Stage y motivo de cada préstamo. Cada uno recibe un solo motivo, el primero que aplica.

    ``estados_stage_2`` fuerza estados completos a Stage 2. Por defecto es 16-30 días de mora;
    con ``()`` todos siguen la regla general.
    """
    e = pd.Series(np.asarray(estado, dtype=object))
    dias = e.map(DIAS_MORA_MINIMOS)
    if dias.isna().any():
        raise ValueError(f"Estados sin regla: {sorted(e[dias.isna()].astype(str).unique())}")
    condiciones = [e.isin(ESTADOS_STAGE_3), np.asarray(sicr, dtype=bool), dias > DIAS_BACKSTOP,
                   np.asarray(hardship_activo, dtype=bool), e.isin(tuple(estados_stage_2))]
    motivo = np.select(condiciones, ["mora o default", "SICR", "backstop 30 días", "hardship", "mora 16-30 días"], "sin aumento")
    stage = np.select([motivo == "mora o default", motivo != "sin aumento"], [3, 2], 1).astype(np.int8)
    return pd.DataFrame({"stage": stage, "motivo": motivo}, index=estado.index if isinstance(estado, pd.Series) else None)


def calcular_staging(cartera: pd.DataFrame, hazards: pd.DataFrame, modelo: ModeloPD, cortes, pendientes: dict[str, float],
                     ratio: float = RATIO_SICR, piso: float = PISO_SICR,
                     estados_stage_2: Iterable[str] = ESTADOS_STAGE_2) -> pd.DataFrame:
    """Agrega ``pd_orig`` y, por método, ``pd_actual_*``, ``stage_*`` y ``motivo_*``.

    ``pd_actual``, ``stage`` y ``motivo`` son los del método final (``METODO_FINAL``); los demás
    quedan como sensibilidad. ``pendientes`` tiene la pendiente por punto de FICO de
    ``delta_originacion`` y ``delta_mora``.
    """
    c = cartera.copy()
    c["pd_orig"] = pd_anualizada(hazards, c.plazo, c.decil, c.edad)
    for m in METODOS:
        if m == "reemplazo":
            p = pd_anualizada(hazards, c.plazo, decil_con_fico_actual(c, modelo, cortes).decil, c.edad)
        else:
            p = pd_anualizada(hazards, c.plazo, c.decil, c.edad, pendientes[m] * c.delta_fico)
        s = asignar_stage(c.estado, es_sicr(p, c.pd_orig, ratio, piso), c.hardship_activo, estados_stage_2)
        c[f"pd_actual_{m}"], c[f"stage_{m}"], c[f"motivo_{m}"] = p, s.stage, s.motivo
    for col in ("pd_actual", "stage", "motivo"):
        c[col] = c[f"{col}_{METODO_FINAL}"]
    return c


def guardar_staging(con: duckdb.DuckDBPyConnection, staging: pd.DataFrame, destino: Path | str = STAGING_PARQUET) -> Path:
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    salida = str(destino).replace("'", "''")
    con.register("_staging", staging)
    con.execute(f"COPY _staging TO '{salida}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.unregister("_staging")
    return destino
