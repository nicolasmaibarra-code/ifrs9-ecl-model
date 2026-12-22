"""Motor de pérdida esperada (ECL) por préstamo, stage y escenario.

Para un préstamo en Stage 1 o 2:

    ECL = LGD · Σ_t PD_t · EAD_t · DF_t,      DF_t = (1 + tasa / 12)^(-t)

- ``PD_t``: PD marginal del mes futuro ``t`` (default en ese mes, sin default ni prepago
  antes), condicional a la antigüedad y a los meses sin default, por escenario con la variante
  de reemplazo. **Decisión (Nico, 22/12/2026):** es la PD **actualizada por el cambio de FICO**
  (método c del staging, ``tabla_pd_desplazada``), la misma que decide el SICR. La PD del
  segmento de originación (``satelite.tabla_escenarios``) queda como sensibilidad.
- ``EAD_t``: saldo si el default llega en el mes ``t``, con 4 cuotas impagas (``ead.sql_perfil``).
- ``DF_t``: descuento a la tasa del préstamo, como aproximación de la tasa efectiva (B5.5.44).
  Lleva el flujo **desde la fecha del default hasta la fecha de reporte**.
- ``LGD``: modelo fractional logit con ajuste PIT (notebook 04). Ya está medida en valor
  presente **a la fecha del default**: el recupero se descuenta 12 meses a la tasa del préstamo
  (``lgd.lgd_realizada``). Son dos tramos distintos del tiempo, así que no hay doble descuento.

Stage 1 suma los meses ``t <= 12`` (o hasta el vencimiento); Stage 2, toda la vida remanente.

Stage 3: ``ECL = P(charge off) · EAD actual · LGD`` sin factor de descuento.

- **Decisión (Nico, 22/12/2026): Stage 3 con cura.** Para los préstamos con 31-120 días de mora,
  la PD es ``P(charge off | 31-120)``, estimada con flujos de mora por meses desde el último pago
  (``tasa_charge_off``). La **tasa de cura** es su complemento, ``1 - P(charge off)``. Los préstamos en Default quedan con 1. PD = 1 para todos queda como
  sensibilidad.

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
                 meses_stage_1: int = MESES_STAGE_1, pd_stage_3: float = 1.0) -> float:
    """ECL de un préstamo. Versión de referencia, en numpy, del cálculo de cartera.

    ``pd_marginal`` y ``ead`` son los meses futuros ``1..n``. En Stage 3 solo se usa
    ``ead_actual`` (por defecto, ``ead[0]``) y ``pd_stage_3``.
    """
    if stage == 3:
        if not 0 <= pd_stage_3 <= 1:
            raise ValueError("La PD de Stage 3 tiene que estar entre 0 y 1")
        return float(pd_stage_3 * (ead[0] if ead_actual is None else ead_actual) * lgd)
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


def _pd_marginal(h: np.ndarray, hp: np.ndarray, meses_sin_default: int) -> np.ndarray:
    """``estructura_temporal`` para varias filas de hazards de default a la vez (una por desplazamiento)."""
    h = h.copy()
    h[:, :meses_sin_default] = 0
    s = np.cumprod(1 - h - hp, axis=1)
    return np.c_[np.ones(len(h)), s[:, :-1]] * h


def tabla_pd_desplazada(hazards: pd.DataFrame, curvas: dict[str, Curva], desplazamientos,
                        meses_sin_default=(0, MESES_SIN_DEFAULT_AL_DIA)) -> pd.DataFrame:
    """Como ``tabla_pd``, con el log-odds del hazard de cada mes desplazado (columna ``desplazamiento``).

    Es la PD **actualizada** del staging (``staging.pd_remanente``): el desplazamiento por el
    cambio de FICO se suma al log-odds del hazard ya multiplicado por la curva, con el mismo tope
    ``1 - h_p``. Con desplazamiento 0 coincide con ``tabla_pd``.
    """
    x = np.atleast_1d(np.asarray(desplazamientos, dtype=float))
    o = np.exp(x)[:, None]
    filas = []
    for (plazo, decil), g in hazards.groupby(["plazo", "decil"]):
        g = g.sort_values("t")
        hd, hp, fp, fl = g.hd.to_numpy(), g.hp.to_numpy(), g.factor.iloc[0], g.factor_lp.iloc[0]
        curva = {c: f(fp, fl, plazo) for c, f in curvas.items()}
        for edad in range(plazo):
            # la curva va por mes futuro: se alinea con los hazards desde la edad actual
            he, pe = hd[edad:], hp[edad:]
            n = len(he)
            desp = {}
            for c, m in curva.items():
                h = he * m[:n]
                desp[c] = np.minimum(h * o / (1 - h + h * o), 1 - pe)
            for msd in meses_sin_default:
                d = {"plazo": plazo, "decil": decil, "edad": edad, "meses_sin_default": msd,
                     "desplazamiento": np.repeat(x.astype(np.float32), n), "k": np.tile(np.arange(1, n + 1), len(x))}
                d |= {c: _pd_marginal(h, pe, msd).ravel() for c, h in desp.items()}
                filas.append(pd.DataFrame(d))
    t = pd.concat(filas, ignore_index=True)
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
                stage=None, pd_stage_3=1.0) -> np.ndarray:
    """ECL de cada préstamo de ``cartera`` (``id, stage, out_prncp``) con la LGD y el stage dados.

    ``stage`` reemplaza al de la cartera (sensibilidades del staging). ``pd_stage_3`` es la
    probabilidad de charge off de cada préstamo en Stage 3 (escalar o vector).
    """
    s = sumas.set_index("id").reindex(cartera.id)
    st = np.asarray(cartera.stage if stage is None else stage)
    lgd = np.asarray(lgd, dtype=float)
    s12 = s[f"s12_{columna_pd}_{columna_ead}"].fillna(0).to_numpy()
    sv = s[f"svida_{columna_pd}_{columna_ead}"].fillna(0).to_numpy()
    return np.select([st == 1, st == 2, st == 3], [lgd * s12, lgd * sv, lgd * np.asarray(pd_stage_3, dtype=float) * cartera.out_prncp.to_numpy()], np.nan)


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


# --------------------------------------- P(charge off) y cura en Stage 3


def meses_desde_ultimo_pago(ultimo_pago, fecha_reporte) -> np.ndarray:
    u = pd.to_datetime(pd.Series(ultimo_pago))
    f = pd.Timestamp(fecha_reporte)
    return ((f.year - u.dt.year) * 12 + f.month - u.dt.month).to_numpy()


def tasa_charge_off(cohortes: pd.DataFrame, flujo: float, tramos=((None, 1), (2, 2), (3, 3), (4, None))) -> pd.DataFrame:
    """P(charge off | 31-120): probabilidad de terminar en charge off de los préstamos en 31-120 días,
    por meses desde el último pago. La tasa de cura es ``1 - tasa``.

    ``cohortes`` tiene, por meses ``m`` desde el último pago (columna ``meses``): ``charge_off``
    (ya dados de baja de esa cohorte), ``mora_31_120`` y ``mora_temprana`` (gracia y 16-30 días).
    Si la cartera es estable, cada cohorte de último pago termina dando ``flujo`` charge offs, los
    mismos que las cohortes ya cerradas. Los que faltan salen de los que siguen en mora:

        P(charge off | 31-120, m) = (flujo - charge_off_m) / (mora_31_120_m + mora_temprana_m)

    Recortada a ``[0, 1]``. Los que siguen al día no aportan: un préstamo al día ya pagó en el
    mes de reporte, así que no pertenece a las cohortes de ``m >= 1``.

    ``tramos`` agrupa cohortes ``(desde, hasta)``, con ``None`` abierto. El tramo abierto se estima
    solo con la cohorte ``desde``: las más viejas ya están casi cerradas (sus charge offs son el
    flujo mismo) y la fórmula no les aplica. La cohorte de ``m <= 1``
    no se puede estimar así: sus charge offs futuros también salen de préstamos que hoy pagan. Se
    le asigna la tasa de ``m = 2``, el tramo con la cura observable más alta.
    """
    c = cohortes.set_index("meses")
    filas = []
    for lo, hi in tramos:
        k = (c.index >= (lo if lo is not None else -10**6)) & (c.index <= (hi if hi is not None else lo if lo is not None else 10**6))
        g = c[k]
        en_mora = g.mora_31_120.sum() + g.mora_temprana.sum()
        n = len(g)
        p = np.nan if (lo is None or en_mora == 0) else (n * flujo - g.charge_off.sum()) / en_mora
        tramo = f"0-{hi}" if lo is None else (f"{lo}+" if hi is None else (str(lo) if lo == hi else f"{lo}-{hi}"))
        filas.append({"tramo": tramo,
                      "desde": lo, "hasta": hi, "cohortes": n, "charge_off": g.charge_off.sum(), "mora_31_120": g.mora_31_120.sum(),
                      "mora_temprana": g.mora_temprana.sum(), "tasa_bruta": p})
    t = pd.DataFrame(filas)
    t["tasa"] = t.tasa_bruta.clip(0, 1)
    t.loc[t.desde.isna(), "tasa"] = t.loc[t.desde == 2, "tasa"].iloc[0]
    return t


def pd_stage_3(estado, meses, tasas: pd.DataFrame) -> np.ndarray:
    """P(charge off) de cada préstamo: la del tramo de meses desde el último pago en 31-120 días.

    Default y los préstamos sin ningún pago (``meses`` faltante) quedan con 1.
    """
    m = np.asarray(meses, dtype=float)
    p = np.ones(len(m))
    for r in tasas.itertuples():
        k = (m >= (-np.inf if pd.isna(r.desde) else r.desde)) & (m <= (np.inf if pd.isna(r.hasta) else r.hasta))
        p[k] = r.tasa
    return np.where(np.asarray(estado) == "Late (31-120 days)", p, 1.0)
