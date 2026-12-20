"""PD de por vida: tabla de múltiples decrementos en tiempo discreto.

Un préstamo vivo puede salir de la cartera por dos causas que compiten: **default** y
**prepago**. El módulo estima la probabilidad mensual de cada una (hazard) por segmento de
riesgo y plazo, y arma con ellas la estructura temporal de la PD.

1. ``guardar_eventos``: tiempo y causa de salida de cada préstamo, con su PD 12m.
2. ``tabla_exposicion``: expuestos, defaults y prepagos por segmento y mes en libros (MOB).
   Se calcula agregando, sin expandir a un panel préstamo-mes.
3. ``ajustar_hazards``: suavizado con un GLM binomial y splines.
4. ``estructura_temporal``: supervivencia, PD marginal y PD acumulada.
5. ``factor_pit``: escala los hazards de default para que la PD acumulada a 12 meses coincida
   con la PD 12m del segmento. Hay dos factores por segmento: el point-in-time y el de
   largo plazo, y ``perfil_factor`` pasa de uno al otro (reversión).
6. ``pd_condicional``: PD futura de un préstamo que ya sobrevivió ``edad`` meses.

Convención: los vectores de hazards empiezan en ``t = 1`` (posición 0) y llegan hasta el plazo.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED
from ecl.data.cohortes import LOANS_DEV_PARQUET, MESES_HASTA_DEFAULT, obtener_fecha_reporte
from ecl.models.pd_12m import MODELO_PD12M_PIT_JSON, ModeloPD, sql_variables

EVENTOS_PARQUET = DATA_PROCESSED / "pd_lifetime_eventos.parquet"
HAZARDS_PARQUET = DATA_PROCESSED / "pd_lifetime_hazards.parquet"
CORTES_JSON = DATA_PROCESSED / "pd_lifetime_cortes.json"

INICIO = date(2012, 1, 1)
PLAZOS = (36, 60)

# Reversión del factor PIT al de largo plazo (decisión de Nico, 20/12/2026): PIT pleno los
# primeros 12 meses y transición lineal hasta el mes 36.
MESES_PIT = 12
MES_REVERSION = 36

# Período del promedio largo: las cosechas con 12 meses observados, como en el notebook 02.
FIN_LARGO_PLAZO = date(2018, 3, 1)

# Un Fully Paid cuyo último pago cae a un mes o menos del vencimiento terminó a término: la
# última cuota suele acreditarse antes o redondearse en el pago anterior.
TOLERANCIA_PREPAGO = 1


# ------------------------------------------------------------------------- eventos


def sql_eventos(origen: Path | str, fecha_reporte: date) -> str:
    """Causa y mes de salida de cada préstamo.

    - ``default``: mes de default estimado. Como la fecha suma 5 meses al último pago, en los
      que dejan de pagar al final cae después del vencimiento: se imputan al último mes.
    - ``prepago``: cancelados antes de ``term - TOLERANCIA_PREPAGO``.
    - ``termino``: cancelados al vencimiento. Estuvieron expuestos todo el plazo.
    - ``censura``: vivos a la fecha de reporte.
    """
    ruta = str(origen).replace("'", "''")
    mob = "DATE_DIFF('month', issue_d, {})"
    pago = mob.format("last_pymnt_d")
    return f"""
        SELECT id, issue_d, cosecha, term, loan_status_base, es_vivo, es_default, cohorte_resuelta,
            observado_12m, default_12m, out_prncp, last_pymnt_d,
            CASE WHEN es_default THEN 'default' WHEN es_vivo THEN 'censura'
                 WHEN {pago} < term - {TOLERANCIA_PREPAGO} THEN 'prepago' ELSE 'termino' END AS causa,
            CAST(CASE WHEN es_default THEN LEAST(mob_default, term)
                 WHEN es_vivo THEN LEAST({mob.format(f"DATE '{fecha_reporte}'")}, term)
                 WHEN {pago} < term - {TOLERANCIA_PREPAGO} THEN GREATEST({pago}, 1)
                 ELSE term END AS SMALLINT) AS t_salida
        FROM read_parquet('{ruta}')
        WHERE issue_d >= DATE '{INICIO}'
    """


def guardar_eventos(
    con: duckdb.DuckDBPyConnection,
    modelo: ModeloPD | None = None,
    origen: Path | str = LOANS_DEV_PARQUET,
    destino: Path | str = EVENTOS_PARQUET,
    n_segmentos: int = 10,
) -> np.ndarray:
    """Puntúa los préstamos con la PD 12m, les asigna decil y guarda sus eventos.

    Devuelve los cortes de PD entre deciles. La puntuación va por cosecha para no cargar
    todas las variables a la vez.
    """
    modelo = modelo or ModeloPD.cargar(MODELO_PD12M_PIT_JSON)
    ruta = str(origen).replace("'", "''")
    cosechas = [r[0] for r in con.execute(
        f"SELECT DISTINCT cosecha FROM read_parquet('{ruta}') WHERE issue_d >= DATE '{INICIO}' ORDER BY 1").fetchall()]
    partes = []
    for c in cosechas:
        d = con.execute(f"""SELECT id AS id_, {sql_variables(modelo.variables)} FROM read_parquet('{ruta}')
                            WHERE cosecha = {c} AND issue_d >= DATE '{INICIO}'""").df()
        partes.append(pd.DataFrame({"id": d.id_, "pd12": modelo.predecir(d)}))
        del d
    scores = pd.concat(partes, ignore_index=True)
    cortes = np.quantile(scores.pd12, np.arange(1, n_segmentos) / n_segmentos)
    scores["decil"] = (np.searchsorted(cortes, scores.pd12, side="right") + 1).astype(np.int8)

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    salida = str(destino).replace("'", "''")
    con.register("_scores", scores)
    con.execute(f"""COPY (SELECT e.*, s.pd12, s.decil
                          FROM ({sql_eventos(origen, obtener_fecha_reporte(con, origen))}) e JOIN _scores s USING (id))
                    TO '{salida}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.unregister("_scores")
    return cortes


def tabla_exposicion(con: duckdb.DuckDBPyConnection, eventos: str, donde: str = "TRUE") -> pd.DataFrame:
    """Expuestos, defaults y prepagos por plazo, decil y mes.

    Un préstamo está expuesto en cada mes hasta el de su salida inclusive, así que los
    expuestos en ``t`` son los que salen en ``t`` o después: alcanza con contar salidas por
    mes y acumular desde el final. ``eventos`` es una tabla o un ``read_parquet(...)``.
    """
    d = con.execute(f"""
        SELECT CAST(term AS INTEGER) AS plazo, CAST(decil AS INTEGER) AS decil, CAST(t_salida AS INTEGER) AS t,
               COUNT(*) AS salidas, COUNT(*) FILTER (WHERE causa = 'default') AS defaults,
               COUNT(*) FILTER (WHERE causa = 'prepago') AS prepagos
        FROM {eventos} WHERE {donde} GROUP BY ALL""").df()
    partes = []
    for (plazo, decil), g in d.groupby(["plazo", "decil"]):
        g = g.set_index("t")[["salidas", "defaults", "prepagos"]].reindex(range(0, plazo + 1), fill_value=0)
        g["expuestos"] = g.salidas[::-1].cumsum()[::-1]
        partes.append(g.loc[1:].reset_index().assign(plazo=plazo, decil=decil))
    t = pd.concat(partes, ignore_index=True)
    return t[["plazo", "decil", "t", "expuestos", "defaults", "prepagos"]]


# ------------------------------------------------------------------------- hazards


def ajustar_hazards(tabla: pd.DataFrame, causa: str, gl: int = 6) -> tuple[pd.DataFrame, dict]:
    """Suaviza los hazards de una causa con un GLM binomial sobre los datos agregados.

    Para cada plazo: ``logit h(t) = spline(t) + decil + decil lineal × spline(t)``. La
    interacción deja que la forma de la curva, y no solo su nivel, dependa del riesgo. Los
    meses especiales van con un término propio para que el spline no los suavice:

    - default: spline en ``log(t)``, que sube rápido al principio. Antes del mes 5 el hazard
      es 0 por la definición de la fecha, y el último mes junta los defaults posteriores al
      vencimiento.
    - prepago: spline en ``t``. El mes 1 junta los cancelados antes de la primera cuota. Es 0
      en los últimos meses, donde cancelar ya es pagar a término.

    Devuelve la tabla con la columna ``hd`` o ``hp`` y las medidas de ajuste por plazo.
    """
    import patsy
    import statsmodels.api as sm

    col, sal, var, esp = {
        "default": ("defaults", "hd", "np.log(t)", "t == plazo"),
        "prepago": ("prepagos", "hp", "t", "t == 1"),
    }[causa]
    d = tabla.copy()
    d[sal] = 0.0
    d["especial"] = d.eval(esp).astype(float)
    d["riesgo"] = (d.decil - d.decil.mean()) / d.decil.max()
    if causa == "default":
        usar = d.t >= MESES_HASTA_DEFAULT
    else:
        usar = d.t < d.plazo - TOLERANCIA_PREPAGO
    s = f"cr({var}, df={gl}, constraints='center')"
    formula = f"{s} + C(decil) + especial + riesgo:{s} + riesgo:especial"

    ajuste = {}
    for plazo, g in d[usar].groupby("plazo"):
        x = patsy.dmatrix(formula, g, return_type="dataframe")
        con_datos = (g.expuestos > 0).to_numpy()
        y = np.column_stack([g[col], g.expuestos - g[col]])[con_datos]
        r = sm.GLM(y, x[con_datos], family=sm.families.Binomial()).fit()
        d.loc[g.index, sal] = np.asarray(r.predict(x))
        ajuste[int(plazo)] = {"parametros": int(r.df_model) + 1, "aic": float(r.aic),
                              "dispersion": float(r.pearson_chi2 / r.df_resid)}
    return d.drop(columns=["especial", "riesgo"]), ajuste


# ------------------------------------------------------------- estructura temporal


def estructura_temporal(hd, hp) -> pd.DataFrame:
    """Supervivencia y probabilidades de salida por causa a partir de los hazards.

    ``S(t) = Π (1 - h_d - h_p)`` y ``PD marginal(t) = S(t-1) · h_d(t)``.
    """
    hd, hp = np.asarray(hd, dtype=float), np.asarray(hp, dtype=float)
    if (hd < 0).any() or (hp < 0).any() or (hd + hp > 1).any():
        raise ValueError("Los hazards tienen que ser no negativos y sumar a lo sumo 1")
    s = np.cumprod(1 - hd - hp)
    previa = np.r_[1.0, s[:-1]]
    return pd.DataFrame({
        "t": np.arange(1, len(hd) + 1), "supervivencia": s, "pd_marginal": previa * hd,
        "pd_acumulada": np.cumsum(previa * hd), "prepago_acumulado": np.cumsum(previa * hp),
    })


def factor_pit(hd, hp, pd_objetivo: float, meses: int = 12) -> float:
    """Factor constante sobre ``hd`` que lleva la PD acumulada a ``meses`` a ``pd_objetivo``.

    No alcanza con dividir las dos PD: con hazards de default más altos quedan menos
    préstamos expuestos, así que la PD acumulada no es proporcional al factor.
    """
    from scipy.optimize import brentq

    hd, hp = np.asarray(hd, dtype=float)[:meses], np.asarray(hp, dtype=float)[:meses]
    tope = float(((1 - hp[hd > 0]) / hd[hd > 0]).min()) * (1 - 1e-9)

    def brecha(k):
        return estructura_temporal(hd * k, hp).pd_acumulada.iloc[-1] - pd_objetivo

    return float(brentq(brecha, 0, tope, xtol=1e-12))


def perfil_factor(f_pit: float, f_lp: float, meses: int, meses_pit: int = MESES_PIT,
                  mes_reversion: int = MES_REVERSION) -> np.ndarray:
    """Factor sobre ``h_d`` para los meses ``1..meses``.

    Vale ``f_pit`` hasta ``meses_pit``, ``f_lp`` desde ``mes_reversion`` y se interpola
    linealmente en el medio.
    """
    if not 0 <= meses_pit < mes_reversion:
        raise ValueError("Tiene que ser 0 <= meses_pit < mes_reversion")
    return np.interp(np.arange(1, meses + 1), [meses_pit, mes_reversion], [f_pit, f_lp])


def ajuste_largo_plazo(con: duckdb.DuckDBPyConnection, eventos: str) -> tuple[float, float]:
    """Desplazamiento de intercepto que lleva la PD 12m PIT al promedio largo.

    Misma calibración *in the large* del notebook 02 (``ajuste_intercepto``), con objetivo
    igual a la tasa de default a 12 meses de todas las cosechas observadas entre 2012-01 y
    2018-03. Devuelve ``(ajuste, tasa objetivo)``; el ajuste es relativo al modelo PIT.
    """
    from ecl.models.pd_12m import ajuste_intercepto

    d = con.execute(f"""SELECT pd12, CAST(default_12m AS INTEGER) AS y FROM {eventos}
                        WHERE observado_12m AND issue_d <= DATE '{FIN_LARGO_PLAZO}'""").df()
    tasa = float(d.y.mean())
    return ajuste_intercepto(d.pd12, tasa), tasa


def pd_condicional(hd, hp, edad: int, horizonte: int | None = None, meses_sin_default: int = 0,
                   factor=None) -> np.ndarray:
    """PD marginal futura de un préstamo vivo con ``edad`` meses en libros.

    El elemento ``k - 1`` es ``S(edad + k - 1) / S(edad) · h_d(edad + k)``, hasta el plazo
    remanente o ``horizonte``. Con ``edad = 0`` es la PD marginal desde la originación.

    ``meses_sin_default`` anula el hazard de default en los primeros meses. Sirve para un
    préstamo **al día**: como el default se fecha 5 meses después del último pago, no puede
    ocurrir antes; los defaults de esos meses salen de los que ya están en mora.

    ``factor`` multiplica ``h_d`` mes a mes **desde la fecha de evaluación** (el elemento
    ``k - 1`` corresponde al mes ``k`` hacia adelante), porque lo que revierte es la
    situación económica actual y no la antigüedad del préstamo.
    """
    if edad < 0:
        raise ValueError("La edad no puede ser negativa")
    hd, hp = np.array(hd, dtype=float)[edad:], np.asarray(hp, dtype=float)[edad:]
    if factor is not None:
        hd *= np.asarray(factor, dtype=float)[: len(hd)]
    hd[:meses_sin_default] = 0
    return estructura_temporal(hd, hp).pd_marginal.to_numpy()[:horizonte]


def escalar_pit(hazards: pd.DataFrame, pd12: pd.Series, pd12_lp: pd.Series | None = None,
                meses_pit: int = MESES_PIT, mes_reversion: int = MES_REVERSION) -> pd.DataFrame:
    """Agrega los factores, ``hd_pit`` y la estructura temporal de cada segmento.

    ``pd12`` y ``pd12_lp`` son la PD 12m media PIT y de largo plazo, indexadas por
    ``(plazo, decil)``. ``factor`` es el factor PIT y ``factor_lp`` el de largo plazo;
    ``hd_pit`` aplica el perfil de reversión con el mes contado desde la originación.
    Sin ``pd12_lp`` el factor PIT dura toda la vida.
    """
    partes = []
    for (plazo, decil), g in hazards.groupby(["plazo", "decil"]):
        g = g.sort_values("t").reset_index(drop=True)
        k = factor_pit(g.hd, g.hp, pd12[(plazo, decil)])
        k_lp = k if pd12_lp is None else factor_pit(g.hd, g.hp, pd12_lp[(plazo, decil)])
        hd = g.hd * perfil_factor(k, k_lp, len(g), meses_pit, mes_reversion)
        e = estructura_temporal(hd, g.hp)
        partes.append(g.assign(factor=k, factor_lp=k_lp, hd_pit=hd, **e.drop(columns="t")))
    return pd.concat(partes, ignore_index=True)


def pd_condicional_segmento(hazards: pd.DataFrame, plazo: int, decil: int, edad: int,
                            horizonte: int | None = None, meses_sin_default: int = 0,
                            meses_pit: int = MESES_PIT, mes_reversion: int = MES_REVERSION) -> np.ndarray:
    """PD marginal futura de un préstamo del segmento, con la reversión en tiempo calendario."""
    g = hazards[(hazards.plazo == plazo) & (hazards.decil == decil)].sort_values("t")
    perfil = perfil_factor(g.factor.iloc[0], g.factor_lp.iloc[0], plazo, meses_pit, mes_reversion)
    return pd_condicional(g.hd.to_numpy(), g.hp.to_numpy(), edad, horizonte, meses_sin_default, perfil)


def vectores(hazards: pd.DataFrame, plazo: int, decil: int, escala_pit: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Vectores ``(hd, hp)`` de un segmento, ordenados por mes."""
    g = hazards[(hazards.plazo == plazo) & (hazards.decil == decil)].sort_values("t")
    return g["hd_pit" if escala_pit else "hd"].to_numpy(), g.hp.to_numpy()
