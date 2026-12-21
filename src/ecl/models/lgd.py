"""LGD: pérdida dado default de los préstamos dados de baja.

1. ``guardar_base``: un registro por default con EAD, recupero neto, LGD realizada y las
   variables candidatas. Corre en DuckDB sobre el Parquet.
2. ``lgd_realizada``: ``1 - recupero neto descontado / EAD``, recortada a ``[0, 1]``.
3. ``Preparador``: transforma las variables (recorte de extremos, faltantes, categorías).
4. ``ModeloLGD``: fractional logit, un GLM binomial con link logit sobre la LGD en
   ``[0, 1]`` (Papke y Wooldridge, 1996). Estima bien la media aunque la LGD no sea
   binomial, siempre que se usen errores robustos.

5. ``ajuste_intercepto`` y ``ModeloLGD.recalibrar``: llevan la LGD media ponderada por EAD
   a un nivel objetivo sin cambiar el orden.

Decisiones de Nico: el modelo es el fractional logit (20/12/2026) y se lleva al nivel de las
cosechas 2015-2016, con el mismo criterio point-in-time de la PD (21/12/2026).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED
from ecl.data.cohortes import LOANS_DEV_PARQUET, obtener_fecha_reporte
from ecl.models.pd_12m import CATEGORICAS, desplazar_pd, sql_variables, variables_candidatas

BASE_LGD_PARQUET = DATA_PROCESSED / "lgd_base.parquet"
MODELO_LGD_JSON = DATA_PROCESSED / "lgd_modelo.json"
# Llevado al nivel reciente (point-in-time). Es el que usa la ECL.
MODELO_LGD_PIT_JSON = DATA_PROCESSED / "lgd_modelo_pit.json"

INICIO = date(2012, 1, 1)
# Los 40 préstamos en estado "Default" todavía no tienen el proceso de recupero cerrado.
ESTADO = "Charged Off"
# Meses mínimos entre el default estimado y la fecha de reporte para que el recupero se
# considere completo (ver el notebook 04).
VENTANA_MINIMA = 24
# Supuesto base: el recupero llega 12 meses después del default.
MESES_DESCUENTO = 12
# Desarrollo hasta esta cosecha; test desde la siguiente.
ULTIMA_COSECHA_DESARROLLO = 2014

# Variables propias de la LGD: precio del préstamo y cuánto se había amortizado.
EXTRA = {
    "int_rate": "int_rate",
    "grade": "grade",
    "ead_sobre_monto": "(funded_amnt - total_rec_prncp) / funded_amnt",
    "log_ead": "LN(funded_amnt - total_rec_prncp)",
    "meses_pagados": "DATE_DIFF('month', issue_d, COALESCE(last_pymnt_d, issue_d))",
}
CATEGORICAS_LGD = set(CATEGORICAS) | {"grade", "decil_pd"}


def candidatas() -> list[str]:
    """Originación (las de la PD), las propias de la LGD y el decil de PD 12m."""
    return variables_candidatas() + list(EXTRA) + ["decil_pd"]


# ----------------------------------------------------------------------------- base


def lgd_realizada(ead, recupero, tasa_anual=0.0, meses: int = MESES_DESCUENTO) -> np.ndarray:
    """``1 - recupero / ((1 + tasa/12)^meses · EAD)``, recortada a ``[0, 1]``.

    ``tasa_anual`` es la tasa efectiva del préstamo en tanto por uno.
    """
    ead, recupero = np.asarray(ead, dtype=float), np.asarray(recupero, dtype=float)
    if (ead <= 0).any():
        raise ValueError("La EAD tiene que ser positiva")
    descuento = (1 + np.asarray(tasa_anual, dtype=float) / 12) ** -meses
    return np.clip(1 - recupero * descuento / ead, 0, 1)


def sql_base(origen: Path | str, eventos: Path | str, fecha_reporte: date) -> str:
    """Defaults dados de baja con su EAD, recupero y variables. Incluye los de EAD <= 0
    para poder contarlos; ``guardar_base`` los marca."""
    ruta, ev = (str(p).replace("'", "''") for p in (origen, eventos))
    extra = ", ".join(f"{v} AS {k}" for k, v in EXTRA.items())
    return f"""
        SELECT p.id, p.issue_d, p.cosecha, CAST(p.term AS INTEGER) AS plazo, p.debt_settlement_flag = 'Y' AS acuerdo,
               p.settlement_status, p.funded_amnt,
               p.funded_amnt - p.total_rec_prncp AS ead, p.recoveries - p.collection_recovery_fee AS recupero,
               p.int_rate / 100 AS tasa, LEAST(p.fecha_default_est, DATE '{fecha_reporte}') AS fecha_default,
               DATE_DIFF('month', LEAST(p.fecha_default_est, DATE '{fecha_reporte}'), DATE '{fecha_reporte}') AS ventana,
               e.pd12, CAST(e.decil AS INTEGER) AS decil_pd, {extra}, {sql_variables()}
        FROM read_parquet('{ruta}') p LEFT JOIN (SELECT id, pd12, decil FROM read_parquet('{ev}')) e USING (id)
        WHERE p.loan_status_base = '{ESTADO}' AND p.issue_d >= DATE '{INICIO}'
    """


def guardar_base(con: duckdb.DuckDBPyConnection, origen: Path | str = LOANS_DEV_PARQUET,
                 eventos: Path | str | None = None, destino: Path | str = BASE_LGD_PARQUET) -> pd.DataFrame:
    """Calcula la base, la guarda y la devuelve.

    Columnas agregadas: ``lgd`` (descuento base), ``lgd_sin_descuento``, ``lgd_24m``,
    ``recortada`` (la LGD sin recortar quedaba fuera de [0, 1]), ``completa`` (ventana
    suficiente) y ``muestra`` (desarrollo o test, solo para las completas).
    """
    from ecl.models.pd_lifetime import EVENTOS_PARQUET

    d = con.execute(sql_base(origen, eventos or EVENTOS_PARQUET, obtener_fecha_reporte(con, origen))).df()
    d = d[d.ead > 0].reset_index(drop=True)
    bruta = 1 - d.recupero * (1 + d.tasa / 12) ** -MESES_DESCUENTO / d.ead
    d["recortada"] = (bruta < 0) | (bruta > 1)
    d["lgd"] = lgd_realizada(d.ead, d.recupero, d.tasa)
    d["lgd_sin_descuento"] = lgd_realizada(d.ead, d.recupero)
    d["lgd_24m"] = lgd_realizada(d.ead, d.recupero, d.tasa, 24)
    d["completa"] = d.ventana >= VENTANA_MINIMA
    d["muestra"] = np.where(~d.completa, "incompleta",
                            np.where(d.cosecha <= ULTIMA_COSECHA_DESARROLLO, "desarrollo", "test"))
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(destino, index=False)
    return d


# ------------------------------------------------------------------------- variables


@dataclass
class Preparador:
    """Transformación de una variable, ajustada en desarrollo.

    Numéricas: recorte a los percentiles 1 y 99 y faltantes a la mediana. Solo las
    ``mths_since_*`` llevan además un indicador de faltante, porque ahí faltar significa
    que el evento nunca ocurrió. En el resto el faltante es un artefacto de la fecha:
    los datos de bureau de 2012 están incompletos, y un indicador funcionaría como una
    variable de cosecha. Categóricas: las de menos del 1 % se juntan en
    ``otras`` y la más frecuente queda de referencia.
    """

    variable: str
    categorica: bool
    limites: list[float] = field(default_factory=list)
    mediana: float | None = None
    indicador_faltante: bool = False
    categorias: list[str] = field(default_factory=list)
    hay_otras: bool = False

    @classmethod
    def ajustar(cls, x: pd.Series, variable: str) -> Preparador:
        if variable in CATEGORICAS_LGD:
            s = x.astype("string").fillna("faltante")
            frec = s.value_counts(normalize=True)
            return cls(variable, True, categorias=[str(c) for c in frec[frec >= 0.01].index],
                       hay_otras=bool((frec < 0.01).any()))
        x = pd.to_numeric(x, errors="coerce").astype(float)
        return cls(variable, False, limites=[float(x.quantile(0.01)), float(x.quantile(0.99))],
                   mediana=float(x.median()),
                   indicador_faltante=variable.startswith("mths_since") and bool(x.isna().mean() > 0.01))

    def columnas(self) -> list[str]:
        if self.categorica:
            return [f"{self.variable}={c}" for c in self.categorias[1:]] + [f"{self.variable}=otras"] * self.hay_otras
        return [self.variable] + ([f"{self.variable}_faltante"] if self.indicador_faltante else [])

    def transformar(self, x: pd.Series) -> pd.DataFrame:
        if self.categorica:
            s = x.astype("string").fillna("faltante")
            s = s.where(s.isin(self.categorias), "otras")
            return pd.DataFrame({c: (s == c.split("=", 1)[1]).astype(float).to_numpy() for c in self.columnas()})
        x = pd.to_numeric(x, errors="coerce").astype(float)
        out = {self.variable: x.clip(*self.limites).fillna(self.mediana).to_numpy()}
        if self.indicador_faltante:
            out[f"{self.variable}_faltante"] = x.isna().astype(float).to_numpy()
        return pd.DataFrame(out)


def disenio(df: pd.DataFrame, preparadores: list[Preparador]) -> pd.DataFrame:
    """Matriz de diseño con constante. Las numéricas se estandarizan con la escala de desarrollo
    solo para presentar coeficientes comparables: no cambia las predicciones."""
    partes = [p.transformar(df[p.variable]) for p in preparadores]
    x = pd.concat(partes, axis=1) if partes else pd.DataFrame(index=range(len(df)))
    x.insert(0, "constante", 1.0)
    x.index = df.index
    return x


# ---------------------------------------------------------------------------- modelo


def ajustar_fractional_logit(y, x: pd.DataFrame, pesos=None):
    """GLM binomial con link logit sobre ``y`` en ``[0, 1]`` y errores robustos (HC1)."""
    import statsmodels.api as sm

    y = np.asarray(y, dtype=float)
    if ((y < 0) | (y > 1)).any():
        raise ValueError("La LGD tiene que estar en [0, 1]")
    return sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=pesos).fit(cov_type="HC1")


def ajuste_intercepto(lgd_est, objetivo: float, pesos=None) -> float:
    """Desplazamiento del intercepto que lleva la LGD media a ``objetivo``.

    Es la misma calibración *in the large* de la PD (``pd_12m.ajuste_intercepto``), con la
    media ponderada por ``pesos`` (la EAD), porque la pérdida se mide en dinero.
    """
    from scipy.optimize import brentq

    if not 0 < objetivo < 1:
        raise ValueError("La LGD objetivo tiene que estar entre 0 y 1")
    return float(brentq(lambda a: np.average(desplazar_pd(lgd_est, a), weights=pesos) - objetivo, -10, 10, xtol=1e-10))


@dataclass
class ModeloLGD:
    coeficientes: dict[str, float]
    preparadores: list[Preparador]
    info: dict = field(default_factory=dict)

    @property
    def variables(self) -> list[str]:
        return [p.variable for p in self.preparadores]

    @classmethod
    def ajustar(cls, df: pd.DataFrame, variables: list[str], y: str = "lgd", **info) -> ModeloLGD:
        preps = [Preparador.ajustar(df[v], v) for v in variables]
        r = ajustar_fractional_logit(df[y], disenio(df, preps))
        return cls({k: float(v) for k, v in r.params.items()}, preps, info)

    def predecir(self, df: pd.DataFrame) -> np.ndarray:
        x = disenio(df, self.preparadores)[list(self.coeficientes)]
        return 1 / (1 + np.exp(-(x.to_numpy() @ np.array(list(self.coeficientes.values())))))

    def recalibrar(self, ajuste: float, **info) -> ModeloLGD:
        """Copia del modelo con el intercepto desplazado. El original no cambia."""
        coef = {**self.coeficientes, "constante": self.coeficientes["constante"] + ajuste}
        return ModeloLGD(coef, self.preparadores, {**self.info, "recalibrado": True, "ajuste_intercepto": ajuste, **info})

    def guardar(self, ruta: Path | str = MODELO_LGD_JSON) -> Path:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")
        return ruta

    @classmethod
    def cargar(cls, ruta: Path | str = MODELO_LGD_JSON) -> ModeloLGD:
        d = json.loads(Path(ruta).read_text(encoding="utf-8"))
        d["preparadores"] = [Preparador(**p) for p in d["preparadores"]]
        return cls(**d)


def seleccion_forward(ajuste: pd.DataFrame, validacion: pd.DataFrame, candidatas: list[str], y: str = "lgd",
                      peso: str = "ead", max_variables: int = 12, p_max: float = 0.01,
                      mejora_minima: float = 1e-5) -> pd.DataFrame:
    """Selección hacia adelante con validación temporal interna.

    Los modelos se ajustan en ``ajuste`` (cosechas más viejas) y se comparan por el RMSE
    ponderado por EAD en ``validacion`` (la cosecha siguiente). En cada paso entra la
    variable que más baja ese RMSE, si lo baja al menos ``mejora_minima`` y todos sus
    coeficientes son significativos al ``p_max`` con errores robustos. Con una señal
    débil, el p-valor solo deja entrar variables que no se sostienen en el tiempo.
    """
    preps = {v: Preparador.ajustar(ajuste[v], v) for v in candidatas}
    xa = {v: p.transformar(ajuste[v]).set_index(ajuste.index) for v, p in preps.items()}
    xv = {v: p.transformar(validacion[v]).set_index(validacion.index) for v, p in preps.items()}
    # Sin variación en el ajuste (por ejemplo, datos de bureau que todavía no existían)
    candidatas = [v for v in candidatas if len(xa[v].columns) and (xa[v].std() > 0).all()]

    def rmse(cols):
        a = pd.concat([pd.Series(1.0, index=ajuste.index, name="constante")] + [xa[c] for c in cols], axis=1)
        v = pd.concat([pd.Series(1.0, index=validacion.index, name="constante")] + [xv[c] for c in cols], axis=1)
        r = ajustar_fractional_logit(ajuste[y], a)
        pred = 1 / (1 + np.exp(-(v.to_numpy() @ r.params.to_numpy())))
        return metricas(validacion[y], pred, validacion[peso])["rmse"], r

    elegidas, actual = [], rmse([])[0]
    pasos = [{"paso": 0, "variable": "(solo constante)", "rmse_validacion": actual, "mejora": np.nan}]
    while len(elegidas) < max_variables:
        mejor = None
        for c in candidatas:
            if c in elegidas:
                continue
            try:
                e, r = rmse(elegidas + [c])
            except np.linalg.LinAlgError:  # colineal con las ya elegidas (p. ej. mismos faltantes)
                continue
            if e < actual - mejora_minima and (r.pvalues[xa[c].columns] < p_max).all() and (mejor is None or e < mejor[1]):
                mejor = (c, e)
        if mejor is None:
            break
        elegidas.append(mejor[0])
        pasos.append({"paso": len(elegidas), "variable": mejor[0], "rmse_validacion": mejor[1], "mejora": actual - mejor[1]})
        actual = mejor[1]
    return pd.DataFrame(pasos)


# ------------------------------------------------------------------------ validación


def metricas(y, pred, pesos=None) -> dict[str, float]:
    """MAE, RMSE y medias observada y predicha, ponderadas por ``pesos`` (la EAD)."""
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    w = np.ones_like(y) if pesos is None else np.asarray(pesos, dtype=float)
    e = y - pred
    return {"mae": float(np.average(np.abs(e), weights=w)), "rmse": float(np.sqrt(np.average(e**2, weights=w))),
            "observada": float(np.average(y, weights=w)), "predicha": float(np.average(pred, weights=w))}
