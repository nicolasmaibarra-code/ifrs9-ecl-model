"""Motor de pérdida esperada (ECL) por préstamo, stage y escenario.

Para un préstamo en Stage 1 o 2:

    ECL = LGD · Σ_t PD_t · EAD_t · DF_t,      DF_t = (1 + tasa / 12)^(-t)

- ``PD_t``: PD marginal del mes futuro ``t`` (default en ese mes, sin default ni prepago
  antes), condicional a la antigüedad y a los meses sin default (``satelite.tabla_escenarios``).
- ``EAD_t``: saldo si el default llega en el mes ``t``, con 4 cuotas impagas (``ead.sql_perfil``).
- ``DF_t``: descuento a la tasa del préstamo, como aproximación de la tasa efectiva (B5.5.44).
  Lleva el flujo **desde la fecha del default hasta la fecha de reporte**.
- ``LGD``: modelo fractional logit con ajuste PIT (notebook 04). Ya está medida en valor
  presente **a la fecha del default**: el recupero se descuenta 12 meses a la tasa del préstamo
  (``lgd.lgd_realizada``). Son dos tramos distintos del tiempo, así que no hay doble descuento.

Stage 1 suma los meses ``t <= 12`` (o hasta el vencimiento); Stage 2, toda la vida remanente.

Stage 3: el default ya ocurrió (PD = 1). ``ECL = EAD actual · LGD`` sin factor de descuento:

- La EAD actual es el saldo de capital. Esos préstamos ya no pagan, así que el saldo incluye el
  capital de las cuotas impagas; es la misma regla que el perfil de EAD en ``t = 1``.
- El descuento del recupero ya está en la LGD. Los préstamos con 31-120 días de mora llegan a
  la fecha estimada de default en menos de 4 meses; no se descuenta ese tramo.

Ponderar la PD por escenario o ponderar la ECL da lo mismo, porque la LGD y la EAD no dependen
del escenario y la ECL es lineal en la PD.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED
from ecl.models import pd_lifetime as L
from ecl.models import satelite as F

ECL_PRESTAMO_PARQUET = DATA_PROCESSED / "ecl_prestamo.parquet"
MESES_STAGE_1 = 12
ESCENARIOS = (*F.PESOS, "ponderado")
CLAVE_PD = ["plazo", "decil", "edad", "meses_sin_default", "k"]
# Meses sin default posibles para un préstamo al día (notebook 03)
MESES_SIN_DEFAULT_AL_DIA = 4

Curva = Callable[[float, float, int], np.ndarray]


# ----------------------------------------------------------------- un préstamo


def descuento(tasa_mensual, t) -> np.ndarray:
    """Factor de descuento ``(1 + tasa)^(-t)`` con la tasa mensual del préstamo."""
    return (1 + np.asarray(tasa_mensual, dtype=float)) ** -np.asarray(t, dtype=float)


def ecl_prestamo(pd_marginal, ead, tasa_mensual: float, lgd: float, stage: int, ead_actual: float | None = None,
                 meses_stage_1: int = MESES_STAGE_1) -> float:
    """ECL de un préstamo. Versión de referencia, en numpy, del cálculo de cartera.

    ``pd_marginal`` y ``ead`` son los meses futuros ``1..n``. En Stage 3 solo se usa
    ``ead_actual`` (por defecto, ``ead[0]``).
    """
    if stage == 3:
        return float((ead[0] if ead_actual is None else ead_actual) * lgd)
    p, e = np.asarray(pd_marginal, dtype=float), np.asarray(ead, dtype=float)
    n = min(len(p), len(e), meses_stage_1 if stage == 1 else len(p))
    t = np.arange(1, n + 1)
    return float(lgd * np.sum(p[:n] * e[:n] * descuento(tasa_mensual, t)))


def ponderar_ecl(ecl: dict[str, float], pesos: dict[str, float] = F.PESOS) -> float:
    if not np.isclose(sum(pesos.values()), 1):
        raise ValueError("Los pesos tienen que sumar 1")
    return float(sum(w * ecl[n] for n, w in pesos.items()))


# ---------------------------------------------------------------- tabla de PD


def curvas_escenario(factores: pd.DataFrame, variante: str = F.VARIANTE_FINAL, sufijo: str = "") -> dict[str, Curva]:
    """Multiplicador del hazard de cada escenario, como en ``satelite.pd_escenario``."""
    return {f"{n}{sufijo}": (lambda fp, fl, m, f=factores[n].to_numpy(): F.multiplicador(fp, fl, f, m, variante)) for n in F.PESOS}


CURVAS_REFERENCIA: dict[str, Curva] = {
    # nivel de largo plazo todos los meses: el punto de partida del waterfall
    "largo_plazo": lambda fp, fl, m: np.full(m, fl),
    # factor PIT y reversión del notebook 03, sin escenarios
    "sin_escenario": lambda fp, fl, m: L.perfil_factor(fp, fl, m),
}


def tabla_pd(hazards: pd.DataFrame, curvas: dict[str, Curva], meses_sin_default=(0, MESES_SIN_DEFAULT_AL_DIA)) -> pd.DataFrame:
    """PD marginal por segmento, antigüedad, meses sin default y mes futuro, una columna por curva."""
    filas = []
    for (plazo, decil), g in hazards.groupby(["plazo", "decil"]):
        g = g.sort_values("t")
        hd, hp, fp, fl = g.hd.to_numpy(), g.hp.to_numpy(), g.factor.iloc[0], g.factor_lp.iloc[0]
        mult = {c: f(fp, fl, plazo) for c, f in curvas.items()}
        for edad in range(plazo):
            for msd in meses_sin_default:
                d = {"plazo": plazo, "decil": decil, "edad": edad, "meses_sin_default": msd, "k": np.arange(1, plazo - edad + 1)}
                d |= {c: L.pd_condicional(hd, hp, edad, None, msd, m) for c, m in mult.items()}
                filas.append(pd.DataFrame(d))
    t = pd.concat(filas, ignore_index=True)
    for c in CLAVE_PD:
        t[c] = t[c].astype(np.int16)
    return t


def tabla_pd_desplazada(hazards: pd.DataFrame, curvas: dict[str, Curva], desplazamientos,
                        meses_sin_default=(0, MESES_SIN_DEFAULT_AL_DIA)) -> pd.DataFrame:
    """Como ``tabla_pd``, con el log-odds del hazard de cada mes desplazado (columna ``desplazamiento``).

    Es la PD **actualizada** del staging (``staging.pd_remanente``): el desplazamiento por el
    cambio de FICO se suma al log-odds del hazard ya multiplicado por la curva.
    """
    partes = []
    for x in np.atleast_1d(desplazamientos):
        o = float(np.exp(x))

        filas = []
        for (plazo, decil), g in hazards.groupby(["plazo", "decil"]):
            g = g.sort_values("t")
            hd, hp, fp, fl = g.hd.to_numpy(), g.hp.to_numpy(), g.factor.iloc[0], g.factor_lp.iloc[0]
            curva = {c: f(fp, fl, plazo) for c, f in curvas.items()}
            for edad in range(plazo):
                # la curva va por mes futuro: se alinea con los hazards desde la edad actual
                he, pe = hd[edad:], hp[edad:]
                mult = {}
                for c, m in curva.items():
                    h = he * m[: len(he)]
                    h2 = np.minimum(h * o / (1 - h + h * o), (1 - pe) * (1 - 1e-12))  # mismo tope que staging.pd_remanente
                    mult[c] = np.divide(h2, he, out=np.ones_like(he), where=he > 0)
                for msd in meses_sin_default:
                    d = {"plazo": plazo, "decil": decil, "edad": edad, "meses_sin_default": msd, "k": np.arange(1, plazo - edad + 1)}
                    d |= {c: L.pd_condicional(he, pe, 0, None, msd, m) for c, m in mult.items()}
                    filas.append(pd.DataFrame(d))
        partes.append(pd.concat(filas, ignore_index=True).assign(desplazamiento=np.float32(x)))
    t = pd.concat(partes, ignore_index=True)
    for c in CLAVE_PD:
        t[c] = t[c].astype(np.int16)
    return t


def agregar_ponderado(t: pd.DataFrame, sufijo: str = "", pesos: dict[str, float] = F.PESOS) -> pd.DataFrame:
    t[f"ponderado{sufijo}"] = F.ponderar({n: t[f"{n}{sufijo}"] for n in pesos}, pesos)
    return t


def pd_del_parquet(ruta=F.ESCENARIOS_PD_PARQUET, variante: str | None = None, sufijo: str = "") -> pd.DataFrame:
    """Columnas por escenario de ``escenarios_pd.parquet``; por defecto, la variante del motor."""
    t = pd.read_parquet(ruta)
    t = t[t.por_defecto] if variante is None else t[t.variante == variante]
    t = t.pivot_table(index=CLAVE_PD, columns="escenario", values="pd_marginal").reset_index()
    t.columns.name = None
    return t.rename(columns={n: f"{n}{sufijo}" for n in ESCENARIOS})


# -------------------------------------------------------------------- cartera


def meses_sin_default(estado) -> np.ndarray:
    """4 para los préstamos al día; 0 para el resto (gracia y mora temprana)."""
    return np.where(np.asarray(estado) == "Current", MESES_SIN_DEFAULT_AL_DIA, 0).astype(np.int16)


def sumas_descontadas(con: duckdb.DuckDBPyConnection, perfil, prestamos: pd.DataFrame, pds: pd.DataFrame,
                      columnas_pd: Iterable[str], columnas_ead: Iterable[str] = ("ead",),
                      meses_stage_1: int = MESES_STAGE_1, claves_extra: Iterable[str] = ()) -> pd.DataFrame:
    """``Σ PD_t · EAD_t · DF_t`` por préstamo, a 12 meses y en toda la vida, sin la LGD.

    ``prestamos`` tiene ``id, plazo, decil, edad, meses_sin_default, tasa`` (tasa mensual) y las
    ``claves_extra`` que también estén en ``pds`` (por ejemplo, ``desplazamiento``). Se
    hace en DuckDB porque el perfil de EAD tiene una fila por préstamo y mes (24 millones).
    Devuelve ``s12_<pd>_<ead>`` y ``svida_<pd>_<ead>`` y un control de meses sin PD.
    """
    ruta = str(perfil).replace("'", "''")
    extra = list(claves_extra)
    con.register("_prestamos", prestamos[["id", "plazo", "decil", "edad", "meses_sin_default", "tasa", *extra]])
    con.register("_pds", pds[[*CLAVE_PD, *extra, *columnas_pd]])
    cond = "".join(f" AND q.{c} = l.{c}" for c in extra)
    sumas = []
    for c in columnas_pd:
        for e in columnas_ead:
            x = f'q."{c}" * p.{e} * POW(1 + l.tasa, -p.t)'
            sumas += [f'SUM({x}) FILTER (WHERE p.t <= {int(meses_stage_1)}) AS "s12_{c}_{e}"', f'SUM({x}) AS "svida_{c}_{e}"']
    try:
        r = con.execute(f"""
            SELECT p.id, COUNT(*) AS meses, COUNT(q.k) AS meses_con_pd, {", ".join(sumas)}
            FROM read_parquet('{ruta}') p
            JOIN _prestamos l USING (id)
            LEFT JOIN _pds q ON q.plazo = l.plazo AND q.decil = l.decil AND q.edad = l.edad
                             AND q.meses_sin_default = l.meses_sin_default AND q.k = p.t{cond}
            GROUP BY p.id""").df()
    finally:
        con.unregister("_prestamos")
        con.unregister("_pds")
    return r.fillna({c: 0.0 for c in r.columns if c.startswith("s")})


def ecl_cartera(cartera: pd.DataFrame, sumas: pd.DataFrame, lgd, columna_pd: str = "ponderado", columna_ead: str = "ead",
                stage=None) -> np.ndarray:
    """ECL de cada préstamo de ``cartera`` (``id, stage, out_prncp``) con la LGD y el stage dados.

    ``stage`` reemplaza al de la cartera (sensibilidades del staging).
    """
    s = sumas.set_index("id").reindex(cartera.id)
    st = np.asarray(cartera.stage if stage is None else stage)
    lgd = np.asarray(lgd, dtype=float)
    s12 = s[f"s12_{columna_pd}_{columna_ead}"].fillna(0).to_numpy()
    sv = s[f"svida_{columna_pd}_{columna_ead}"].fillna(0).to_numpy()
    return np.select([st == 1, st == 2, st == 3], [lgd * s12, lgd * sv, lgd * cartera.out_prncp.to_numpy()], np.nan)


def resumen(df: pd.DataFrame, por: str, columnas_ecl: Iterable[str] = ("ecl_ponderado",)) -> pd.DataFrame:
    """Préstamos, saldo, ECL y cobertura (ECL / saldo) por grupo, con total."""
    cols = list(columnas_ecl)
    g = df.groupby(por).agg(prestamos=("id", "size"), saldo=("out_prncp", "sum"), **{c: (c, "sum") for c in cols}).reset_index()
    tot = pd.DataFrame([{por: "Total", "prestamos": len(df), "saldo": df.out_prncp.sum(), **{c: df[c].sum() for c in cols}}])
    g[por] = g[por].astype(str)
    g = pd.concat([g, tot], ignore_index=True)
    for c in cols:
        g[f"cobertura{c.removeprefix('ecl')}"] = g[c] / g.saldo
    return g
