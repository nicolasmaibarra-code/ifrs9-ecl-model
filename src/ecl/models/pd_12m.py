"""PD a 12 meses de originación: binning WOE y regresión logística.

El módulo cubre el ciclo completo del modelo base:

1. ``guardar_base``: arma con DuckDB la muestra con variables conocidas al
   originar, el target y la partición train / test / oot.
2. ``ajustar_binning``: discretiza una variable con ``optbinning`` y calcula el
   WOE y el IV de cada tramo. Los valores faltantes forman un tramo propio.
3. ``quitar_correlacionadas`` y ``vif``: selección sobre las variables en WOE.
4. ``ajustar_logistica``: logística que descarta variables con signo contrario al
   esperado o no significativas.
5. ``ModeloPD``: binning y coeficientes en un JSON legible; para predecir no hace
   falta ``optbinning``.
6. ``ajuste_intercepto`` y ``ModeloPD.recalibrar``: llevan el nivel de la PD a una
   tasa objetivo sin cambiar el orden.

Convención del WOE: ``ln(% de no default / % de default)``. Un WOE más alto indica
menos riesgo, así que en la logística todos los coeficientes tienen que ser
**negativos**.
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
from ecl.data.cohortes import LOANS_DEV_PARQUET
from ecl.data.columns import CATEGORICAS, ORIGINACION

BASE_PD12M_PARQUET = DATA_PROCESSED / "pd12m_base.parquet"
MODELO_PD12M_JSON = DATA_PROCESSED / "pd12m_modelo.json"
MODELO_PD12M_PIT_JSON = DATA_PROCESSED / "pd12m_modelo_pit.json"

TARGET = "default_12m"
INICIO_DESARROLLO = date(2012, 1, 1)
INICIO_OOT = date(2016, 1, 1)
FIN_OOT = date(2018, 3, 1)
PROPORCION_TRAIN = 0.7

# Con menos proporción que esta, el WOE de los faltantes es puro ruido: se deja neutro.
# Las categorías más chicas que esto se tratan junto con los faltantes.
MIN_PROPORCION = 0.005

_CODEUDOR = [
    c for c in ORIGINACION if c.startswith("sec_app_") or c.endswith("_joint")
]
# Lending Club las incorpora a fines de 2015: en desarrollo casi no tienen datos.
_BUREAU_NUEVAS = [
    "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m", "mths_since_rcnt_il",
    "total_bal_il", "il_util", "open_rv_12m", "open_rv_24m", "max_bal_bc", "all_util",
    "inq_fi", "total_cu_tl", "inq_last_12m",
]

EXCLUIDAS: dict[str, list[str]] = {
    "Salida del modelo interno de Lending Club": ["grade", "sub_grade", "int_rate", "installment"],
    "Geografía: se usa en forward-looking": ["zip_code", "addr_state"],
    "Co-deudor: más de 90 % de faltantes": _CODEUDOR,
    "Bureau incorporado a fines de 2015: más de 90 % de faltantes en desarrollo": _BUREAU_NUEVAS,
    "Canal o proceso, no describe al deudor": [
        "policy_code", "initial_list_status", "disbursement_method", "application_type",
    ],
    "Fecha de originación: define las muestras": ["issue_d"],
    "Reemplazada por una derivada o duplicada": [
        "funded_amnt", "fico_range_low", "fico_range_high", "earliest_cr_line",
    ],
}

DERIVADAS: dict[str, str] = {
    "fico_medio": "(fico_range_low + fico_range_high) / 2",
    "antiguedad_bureau": "DATE_DIFF('month', earliest_cr_line, issue_d)",
    "monto_sobre_ingreso": "loan_amnt / NULLIF(annual_inc, 0)",
}

# -1 y 999 son códigos de "sin dato" en dti.
_LIMPIEZA = {"dti": "CASE WHEN dti >= 0 AND dti < 999 THEN dti END"}


def variables_candidatas() -> list[str]:
    """Variables de originación admitidas más las derivadas."""
    fuera = {c for cols in EXCLUIDAS.values() for c in cols}
    return [c for c in ORIGINACION if c not in fuera] + list(DERIVADAS)


def es_categorica(variable: str) -> bool:
    return variable in CATEGORICAS


# --------------------------------------------------------------------------- datos


def sql_variables(variables: list[str] | None = None) -> str:
    """Columnas del modelo (limpias y derivadas) para un SELECT sobre los préstamos."""
    return ", ".join(
        f"{_LIMPIEZA.get(c) or DERIVADAS.get(c) or _q(c)} AS {_q(c)}"
        for c in (variables or variables_candidatas())
    )


def sql_base(origen: Path | str = LOANS_DEV_PARQUET) -> str:
    """Muestra de la PD 12m con su partición.

    ``train`` y ``test`` reparten 70/30 las cosechas de desarrollo, estratificando
    por target. El orden sale de un hash del ``id``: la partición es reproducible y
    no depende del orden de las filas en el archivo.
    """
    ruta = str(origen).replace("'", "''")
    return f"""
        SELECT id, issue_d, cosecha, grade, CAST({TARGET} AS TINYINT) AS {TARGET},
            CASE WHEN issue_d >= DATE '{INICIO_OOT}' THEN 'oot'
                 WHEN ROW_NUMBER() OVER (PARTITION BY issue_d >= DATE '{INICIO_OOT}', {TARGET}
                                         ORDER BY MD5(id), id)
                      <= {PROPORCION_TRAIN} * COUNT(*) OVER (
                          PARTITION BY issue_d >= DATE '{INICIO_OOT}', {TARGET})
                 THEN 'train' ELSE 'test' END AS muestra,
            {sql_variables()}
        FROM read_parquet('{ruta}')
        WHERE observado_12m AND issue_d BETWEEN DATE '{INICIO_DESARROLLO}' AND DATE '{FIN_OOT}'
    """


def guardar_base(
    con: duckdb.DuckDBPyConnection,
    origen: Path | str = LOANS_DEV_PARQUET,
    destino: Path | str = BASE_PD12M_PARQUET,
) -> int:
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    ruta = str(destino).replace("'", "''")
    con.execute(f"COPY ({sql_base(origen)}) TO '{ruta}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return con.execute(f"SELECT COUNT(*) FROM read_parquet('{ruta}')").fetchone()[0]


def _q(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'


# ------------------------------------------------------------------------- binning


@dataclass
class Binning:
    """Tramos de una variable con su WOE. Los tramos numéricos son ``[a, b)``."""

    variable: str
    categorica: bool
    cortes: list[float] = field(default_factory=list)
    categorias: dict[str, int] = field(default_factory=dict)
    n: list[int] = field(default_factory=list)
    defaults: list[int] = field(default_factory=list)
    woe: list[float] = field(default_factory=list)
    n_faltantes: int = 0
    defaults_faltantes: int = 0
    woe_faltantes: float = 0.0
    iv: float = 0.0

    def indices(self, x) -> np.ndarray:
        """Número de tramo de cada valor; -1 si falta, es una categoría nueva o es muy chica."""
        s = pd.Series(x)
        if self.categorica:
            return s.map(self.categorias).fillna(-1).to_numpy(dtype=np.int16)
        v = s.to_numpy(dtype=np.float64, na_value=np.nan)
        idx = np.searchsorted(np.asarray(self.cortes), v, side="right").astype(np.int16)
        idx[np.isnan(v)] = -1
        return idx

    def transformar(self, x) -> np.ndarray:
        """Reemplaza cada valor por el WOE de su tramo."""
        # El último elemento es el de faltantes: el índice -1 cae ahí.
        return np.asarray([*self.woe, self.woe_faltantes], dtype=np.float32)[self.indices(x)]

    def etiquetas(self) -> list[str]:
        if self.categorica:
            return [", ".join(c for c, i in self.categorias.items() if i == k) for k in range(len(self.n))]
        b = [-np.inf, *self.cortes, np.inf]
        return [f"[{lo:.4g}, {hi:.4g})" if np.isfinite(lo) else f"< {hi:.4g}" if np.isfinite(hi) else "todos"
                for lo, hi in zip(b[:-1], b[1:])]

    def tabla(self) -> pd.DataFrame:
        t = pd.DataFrame({"tramo": self.etiquetas(), "n": self.n, "defaults": self.defaults, "woe": self.woe})
        if self.n_faltantes:
            t.loc[len(t)] = ["Faltante u otras" if self.categorica else "Faltante", self.n_faltantes, self.defaults_faltantes, self.woe_faltantes]
        t["tasa"] = t.defaults / t.n
        t["participacion"] = t.n / t.n.sum()
        return t


def calcular_woe(n, d) -> tuple[np.ndarray, float]:
    """WOE por tramo e IV total. Suma 0,5 donde un tramo no tiene casos de una clase."""
    n, d = np.asarray(n, dtype=float), np.asarray(d, dtype=float)
    buenos, malos = n - d, d
    cero = (buenos == 0) | (malos == 0)
    pb = np.where(cero, buenos + 0.5, buenos) / buenos.sum()
    pm = np.where(cero, malos + 0.5, malos) / malos.sum()
    woe = np.log(pb / pm)
    return woe, float(((pb - pm) * woe).sum())


def ajustar_binning(x, y, variable: str, categorica: bool = False, max_tramos: int = 6) -> Binning:
    """Discretización óptima con ``optbinning``.

    En las numéricas se exige que la tasa de default sea monótona entre tramos: evita
    ajustar ruido y mantiene el modelo explicable. Cada tramo tiene al menos 5 % de los casos.
    """
    from optbinning import OptimalBinning

    s, y = pd.Series(x).reset_index(drop=True), np.asarray(y).astype(int)
    if categorica:
        frec = s.value_counts(normalize=True)
        s = s.astype(object).where(s.isin(frec.index[frec >= MIN_PROPORCION]))
    falta = s.isna().to_numpy()
    comunes = dict(name=variable, max_n_bins=max_tramos, min_bin_size=0.05)
    b = Binning(variable, categorica)
    if categorica:
        v = s[~falta].astype(str).to_numpy(dtype=object)
        ob = OptimalBinning(dtype="categorical", **comunes).fit(v, y[~falta])
        cats = np.unique(v.astype(str)).astype(object)
        grupo = np.asarray(ob.transform(cats, metric="indices"), dtype=int)
        renum = {g: i for i, g in enumerate(sorted(set(grupo)))}
        b.categorias = {str(c): renum[g] for c, g in zip(cats, grupo)}
    else:
        v = s[~falta].to_numpy(dtype=np.float64)
        ob = OptimalBinning(dtype="numerical", monotonic_trend="auto_asc_desc", **comunes).fit(v, y[~falta])
        b.cortes = [float(c) for c in ob.splits]

    idx = b.indices(s)
    k = (max(b.categorias.values()) + 1) if categorica else len(b.cortes) + 1
    n = np.bincount(idx[~falta], minlength=k)
    d = np.bincount(idx[~falta], weights=y[~falta], minlength=k).astype(int)
    b.n, b.defaults = n.tolist(), d.tolist()
    b.n_faltantes, b.defaults_faltantes = int(falta.sum()), int(y[falta].sum())

    if falta.mean() >= MIN_PROPORCION:
        woe, b.iv = calcular_woe([*n, falta.sum()], [*d, y[falta].sum()])
        b.woe_faltantes = float(woe[-1])
        woe = woe[:-1]
    else:
        woe, b.iv = calcular_woe(n, d)
    b.woe = [float(w) for w in woe]
    return b


# ----------------------------------------------------------------------- selección


def quitar_correlacionadas(
    woe: pd.DataFrame, iv: dict[str, float], umbral: float = 0.7
) -> tuple[list[str], pd.DataFrame]:
    """Recorre las variables de mayor a menor IV y descarta las muy correlacionadas."""
    corr = woe.corr().abs()
    quedan: list[str] = []
    fuera = []
    for v in sorted(woe.columns, key=lambda c: -iv[c]):
        if quedan and (r := corr.loc[v, quedan]).max() > umbral:
            fuera.append({"variable": v, "iv": iv[v], "correlacionada_con": r.idxmax(), "r": r.max()})
        else:
            quedan.append(v)
    return quedan, pd.DataFrame(fuera, columns=["variable", "iv", "correlacionada_con", "r"])


def vif(woe: pd.DataFrame) -> pd.Series:
    """Factor de inflación de la varianza: diagonal de la inversa de la matriz de correlación."""
    return pd.Series(np.diag(np.linalg.inv(woe.corr().to_numpy())), index=woe.columns)


def ajustar_logistica(woe: pd.DataFrame, y, p_max: float = 0.01):
    """Logística sobre WOE. Saca de a una las variables con signo positivo y, si no
    quedan, la de mayor p-valor por encima de ``p_max``.

    Devuelve el resultado de statsmodels y la lista de variables descartadas.
    """
    import statsmodels.api as sm

    y = np.asarray(y, dtype=np.float64)
    quedan, fuera = list(woe.columns), []
    while quedan:
        r = sm.Logit(y, sm.add_constant(woe[quedan].astype(np.float64))).fit(disp=0)
        coef, p = r.params.drop("const"), r.pvalues.drop("const")
        if (coef > 0).any():
            v, motivo = coef.idxmax(), "signo contrario al esperado"
        elif p.max() > p_max:
            v, motivo = p.idxmax(), "no significativa"
        else:
            return r, fuera
        fuera.append({"variable": v, "motivo": motivo, "coef": float(coef[v]), "p_valor": float(p[v])})
        quedan.remove(v)
    raise ValueError("Ninguna variable quedó en el modelo")


# ------------------------------------------------------------------- recalibración


def desplazar_pd(pd_est, ajuste: float) -> np.ndarray:
    """Suma ``ajuste`` al log-odds de cada PD."""
    p = np.asarray(pd_est, dtype=np.float64)
    return 1 / (1 + (1 - p) / p * np.exp(-ajuste))


def ajuste_intercepto(pd_est, objetivo: float) -> float:
    """Desplazamiento del intercepto que lleva la PD media a ``objetivo``.

    Es la calibración *in the large*: un solo parámetro, igual para todos los préstamos,
    así que el orden y el Gini no cambian. No tiene fórmula cerrada porque el promedio de
    las PD no es lineal en el intercepto; como es creciente, la raíz es única.
    """
    from scipy.optimize import brentq

    if not 0 < objetivo < 1:
        raise ValueError("La tasa objetivo tiene que estar entre 0 y 1")
    return float(brentq(lambda a: desplazar_pd(pd_est, a).mean() - objetivo, -10, 10, xtol=1e-10))


# -------------------------------------------------------------------------- modelo


@dataclass
class ModeloPD:
    intercepto: float
    coeficientes: dict[str, float]
    binnings: dict[str, Binning]
    info: dict = field(default_factory=dict)

    @property
    def variables(self) -> list[str]:
        return list(self.coeficientes)

    def log_odds(self, df: pd.DataFrame) -> np.ndarray:
        z = np.full(len(df), self.intercepto, dtype=np.float64)
        for v, beta in self.coeficientes.items():
            z += beta * self.binnings[v].transformar(df[v])
        return z

    def predecir(self, df: pd.DataFrame) -> np.ndarray:
        """PD a 12 meses a partir de las variables originales."""
        return 1 / (1 + np.exp(-self.log_odds(df)))

    def recalibrar(self, ajuste: float, **info) -> ModeloPD:
        """Copia del modelo con el intercepto desplazado. El original no cambia."""
        return ModeloPD(self.intercepto + ajuste, dict(self.coeficientes), self.binnings,
                        {**self.info, "recalibrado": True, "ajuste_intercepto": ajuste, **info})

    def guardar(self, ruta: Path | str = MODELO_PD12M_JSON) -> Path:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")
        return ruta

    @classmethod
    def cargar(cls, ruta: Path | str = MODELO_PD12M_JSON) -> ModeloPD:
        d = json.loads(Path(ruta).read_text(encoding="utf-8"))
        d["binnings"] = {k: Binning(**b) for k, b in d["binnings"].items()}
        return cls(**d)


# ---------------------------------------------------------------------- validación


def discriminacion(y, score) -> dict[str, float]:
    """AUC, Gini y KS. ``score`` crece con el riesgo."""
    from sklearn.metrics import roc_auc_score, roc_curve

    auc = roc_auc_score(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    return {"auc": float(auc), "gini": float(2 * auc - 1), "ks": float((tpr - fpr).max())}


def psi(base, actual) -> float:
    """Population Stability Index entre dos distribuciones de conteos por tramo."""
    p = np.maximum(np.asarray(base, dtype=float) / np.sum(base), 1e-6)
    q = np.maximum(np.asarray(actual, dtype=float) / np.sum(actual), 1e-6)
    return float(((q - p) * np.log(q / p)).sum())


def calibracion(y, pd_est, cortes) -> pd.DataFrame:
    """PD media contra tasa observada por tramo de PD, con el test de Jeffreys.

    ``p_jeffreys`` es la probabilidad posterior de que la tasa real sea menor o igual
    que la PD estimada: cerca de 0 indica que el modelo **subestima**, cerca de 1 que
    sobreestima.
    """
    from scipy.stats import beta

    y, pd_est = np.asarray(y), np.asarray(pd_est)
    t = pd.DataFrame({"tramo": np.searchsorted(cortes, pd_est, side="right") + 1, "y": y, "pd": pd_est})
    t = t.groupby("tramo").agg(n=("y", "size"), defaults=("y", "sum"), pd_media=("pd", "mean")).reset_index()
    t["tasa_observada"] = t.defaults / t.n
    t["p_jeffreys"] = beta.cdf(t.pd_media, t.defaults + 0.5, t.n - t.defaults + 0.5)
    return t
