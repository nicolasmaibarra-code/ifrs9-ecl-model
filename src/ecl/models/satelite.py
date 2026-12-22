"""Forward-looking: modelo satélite del default y PD lifetime por escenario.

1. ``tasa_por_trimestre``: tasa de default a 12 meses y PD media esperada de cada trimestre de
   originación. La PD del modelo de originación controla los cambios en la mezcla de deudores.
2. ``variables_macro`` y ``ajustar``: regresión del log-odds observado menos el esperado contra el
   desempleo. Pocos puntos y ventanas superpuestas: errores robustos a autocorrelación (HAC).
3. ``factores_mensuales``: factor sobre las odds del hazard de default en cada mes futuro,
   ``exp(beta · (u_escenario - u_calibración))``. Es 1 cuando el escenario repite las condiciones
   de la ventana de calibración de la PD PIT, así que el ciclo no se cuenta dos veces.
4. ``pd_escenario`` y ``tabla_escenarios``: PD marginal por segmento, antigüedad, mes y escenario,
   más la ponderada.

Escenarios (decisión de Nico, 22/12/2026): los supervisores de la Fed de febrero de 2019,
ponderados 60 % base, 30 % adverso y 10 % severamente adverso.

**Convivencia con el factor PIT y la reversión** (decisión de Nico, 22/12/2026: ``reemplazo``):

- ``reemplazo`` (la variante final): durante el horizonte de 36 meses la PD es el nivel PIT por el
  factor del escenario, sin la reversión lineal de ``pd_lifetime``; desde el mes 37, el nivel largo.
  El factor se mide contra el desempleo de la ventana PIT, así que el escenario ya describe cómo se
  aparta la economía de esas condiciones; revertir además contaría el regreso al promedio dos veces.
- ``multiplicativo`` (sensibilidad): el factor del escenario se aplica encima del perfil PIT con
  reversión.

El horizonte de los escenarios después de la fecha de reporte (2019Q2 a 2022Q1) son 36 meses,
justo donde termina la reversión.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED
from ecl.data import macro as X
from ecl.data.cohortes import LOANS_DEV_PARQUET
from ecl.models import pd_lifetime as L
from ecl.models.pd_12m import MODELO_PD12M_PIT_JSON, ModeloPD, sql_variables

ESCENARIOS_PD_PARQUET = DATA_PROCESSED / "escenarios_pd.parquet"
SATELITE_JSON = DATA_PROCESSED / "satelite.json"

PESOS = {"base": 0.6, "adverso": 0.3, "severo": 0.1}
VARIANTE_FINAL = "reemplazo"
VARIANTES = (VARIANTE_FINAL, "multiplicativo")
DESEMPLEO = "Unemployment rate"

# Trimestres de originación de la PD 12m PIT (notebook 02): 2017-04 a 2018-03.
CALIBRACION = ("2017-04-01", "2018-01-01")
# Último mes observado: la reversión y los escenarios se cuentan desde acá.
FECHA_REPORTE = pd.Timestamp("2019-03-01")
MESES_ESCENARIO = 36


# ----------------------------------------------------------------------- satélite


def tasa_por_trimestre(con: duckdb.DuckDBPyConnection, modelo: ModeloPD | None = None, desde: str = "2008-01-01",
                       hasta: str = "2018-03-01", origen=LOANS_DEV_PARQUET) -> pd.DataFrame:
    """Préstamos, tasa de default a 12 meses y PD media del modelo por trimestre de originación."""
    modelo = modelo or ModeloPD.cargar(MODELO_PD12M_PIT_JSON)
    ruta = str(origen).replace("'", "''")
    partes = []
    for a in range(int(desde[:4]), int(hasta[:4]) + 1):
        d = con.execute(f"""SELECT DATE_TRUNC('quarter', issue_d) AS trimestre, CAST(default_12m AS INTEGER) AS y,
                                   {sql_variables(modelo.variables)}
                            FROM read_parquet('{ruta}')
                            WHERE observado_12m AND issue_d BETWEEN DATE '{desde}' AND DATE '{hasta}' AND YEAR(issue_d) = {a}""").df()
        if len(d):
            d["pd"] = modelo.predecir(d)
            partes.append(d.groupby("trimestre").agg(n=("y", "size"), tasa=("y", "mean"), pd=("pd", "mean")).reset_index())
    return pd.concat(partes, ignore_index=True)


def desempleo_trimestral() -> pd.Series:
    """Desempleo de FRED, promedio trimestral, indexado por el primer día del trimestre."""
    return X.cargar_fred("UNRATE").resample("QS").mean()


def variables_macro(tabla: pd.DataFrame, u: pd.Series) -> pd.DataFrame:
    """Agrega las variables candidatas al trimestre de originación ``q``:

    - ``u12``: desempleo medio de los 4 trimestres siguientes, la ventana del default a 12 meses.
    - ``du``: cambio del desempleo en esa ventana.
    - ``tendencia``: años desde 2015, para la deriva de la cartera que la PD no explica.
    - ``residuo``: log-odds observado menos esperado.
    """
    t = tabla.copy()
    q = pd.to_datetime(t.trimestre)
    t["u12"] = [u.loc[x + pd.DateOffset(months=3): x + pd.DateOffset(months=12)].mean() for x in q]
    t["du"] = [u.loc[x + pd.DateOffset(months=12)] - u.loc[x] for x in q]
    t["tendencia"] = q.dt.year - 2015 + (q.dt.quarter - 1) / 4
    lo = lambda p: np.log(p / (1 - p))  # noqa: E731
    t["residuo"] = lo(t.tasa) - lo(t.pd)
    return t


@dataclass
class Satelite:
    variables: list[str]
    coeficientes: dict[str, float]
    errores: dict[str, float]
    r2: float
    n: int
    u_calibracion: float
    info: dict = field(default_factory=dict)

    @property
    def beta(self) -> float:
        return self.coeficientes["u12"]


def ajustar(tabla: pd.DataFrame, variables=("u12", "tendencia"), desde: str = "2008-01-01") -> Satelite:
    """WLS del residuo contra las variables, pesado por préstamos, con errores HAC (4 rezagos).

    ``u_calibracion`` es el ``u12`` medio de la ventana de calibración PIT.
    """
    import statsmodels.api as sm

    t = tabla[pd.to_datetime(tabla.trimestre) >= pd.Timestamp(desde)]
    r = sm.WLS(t.residuo, sm.add_constant(t[list(variables)]), weights=t.n).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    q = pd.to_datetime(tabla.trimestre)
    cal = tabla[(q >= pd.Timestamp(CALIBRACION[0])) & (q <= pd.Timestamp(CALIBRACION[1]))]
    return Satelite(list(variables), {k: float(v) for k, v in r.params.items()}, {k: float(v) for k, v in r.bse.items()},
                    float(r.rsquared), int(len(t)), float(cal.u12.mean()), {"desde": desde})


# ---------------------------------------------------------------------- escenarios


def desempleo_escenarios() -> pd.DataFrame:
    """Desempleo por trimestre y escenario de la Fed, como columnas."""
    e = X.cargar_escenarios()
    return pd.DataFrame({n: e[n].set_index("trimestre")[DESEMPLEO] for n in X.ESCENARIOS})


def factor_escenario(u, beta: float, u_cal: float) -> np.ndarray:
    """Multiplicador de las odds del hazard: ``exp(beta · (u - u_cal))``."""
    return np.exp(beta * (np.asarray(u, dtype=float) - u_cal))


def factores_mensuales(escenarios: pd.DataFrame, beta: float, u_cal: float, meses: int = MESES_ESCENARIO) -> pd.DataFrame:
    """Factor de cada mes futuro ``k = 1..meses`` según el trimestre calendario que le toca.

    El mes 1 es el siguiente a la fecha de reporte (abril de 2019, segundo trimestre).
    """
    fechas = [FECHA_REPORTE + pd.DateOffset(months=k) for k in range(1, meses + 1)]
    trim = [f"{f.year}Q{f.quarter}" for f in fechas]
    faltan = sorted(set(trim) - set(escenarios.index))
    if faltan:
        raise ValueError(f"Los escenarios no cubren {faltan}")
    u = escenarios.loc[trim]
    return pd.DataFrame({n: factor_escenario(u[n], beta, u_cal) for n in escenarios.columns},
                        index=pd.RangeIndex(1, meses + 1, name="k")).assign(trimestre=trim)


def multiplicador(f_pit: float, f_lp: float, factor_esc, meses: int, variante: str = VARIANTE_FINAL) -> np.ndarray:
    """Multiplicador del hazard de default en los meses futuros ``1..meses``.

    ``factor_esc`` (meses ``1..n``) actúa sobre las odds. Acá se aplica como multiplicador del
    hazard, que para hazards chicos es casi lo mismo y mantiene la escala del factor PIT.
    """
    f = np.ones(meses)
    n = min(len(factor_esc), meses)
    f[:n] = np.asarray(factor_esc, dtype=float)[:n]
    if variante == "multiplicativo":
        return L.perfil_factor(f_pit, f_lp, meses) * f
    if variante == "reemplazo":
        base = np.full(meses, f_lp)
        base[:n] = f_pit
        return base * f
    raise ValueError(f"Variante desconocida: {variante}")


def pd_escenario(hazards: pd.DataFrame, plazo: int, decil: int, edad: int, factor_esc, variante: str = VARIANTE_FINAL,
                 meses_sin_default: int = 0) -> np.ndarray:
    """PD marginal futura de un préstamo del segmento con ``edad`` meses, bajo un escenario.

    Con ``factor_esc`` igual a 1 y la variante ``multiplicativo`` coincide con
    ``pd_lifetime.pd_condicional_segmento``.
    """
    g = hazards[(hazards.plazo == plazo) & (hazards.decil == decil)].sort_values("t")
    m = multiplicador(g.factor.iloc[0], g.factor_lp.iloc[0], factor_esc, plazo, variante)
    return L.pd_condicional(g.hd.to_numpy(), g.hp.to_numpy(), edad, None, meses_sin_default, m)


def ponderar(pds: dict[str, np.ndarray], pesos: dict[str, float] = PESOS) -> np.ndarray:
    """Promedio de las PD marginales con los pesos de cada escenario.

    La LGD y la EAD no cambian con el escenario, así que ponderar la PD da la misma ECL que
    ponderar las ECL de cada escenario.
    """
    if not np.isclose(sum(pesos.values()), 1) or min(pesos.values()) < 0:
        raise ValueError("Los pesos tienen que ser no negativos y sumar 1")
    return sum(w * np.asarray(pds[n]) for n, w in pesos.items())


def tabla_escenarios(hazards: pd.DataFrame, factores: pd.DataFrame, pesos: dict[str, float] = PESOS,
                     variantes=VARIANTES, meses_sin_default=(0, 4)) -> pd.DataFrame:
    """PD marginal por segmento, antigüedad, mes futuro, escenario y variante.

    ``por_defecto`` marca las filas de ``VARIANTE_FINAL``, las que lee el motor de ECL; las otras
    variantes quedan como sensibilidad.

    ``meses_sin_default`` 4 es la de los préstamos al día (notebook 03); 0, la del resto.
    """
    filas = []
    for (plazo, decil), g in hazards.groupby(["plazo", "decil"]):
        for edad in range(plazo):
            for v in variantes:
                for msd in meses_sin_default:
                    pds = {n: pd_escenario(g, plazo, decil, edad, factores[n].to_numpy(), v, msd) for n in pesos}
                    pds["ponderado"] = ponderar(pds, pesos)
                    k = np.arange(1, plazo - edad + 1)
                    for n, p in pds.items():
                        filas.append(pd.DataFrame({"plazo": plazo, "decil": decil, "edad": edad, "variante": v, "meses_sin_default": msd,
                                                   "escenario": n, "k": k, "pd_marginal": p}))
    t = pd.concat(filas, ignore_index=True)
    t["por_defecto"] = t.variante == VARIANTE_FINAL
    for c in ("plazo", "decil", "edad", "meses_sin_default", "k"):
        t[c] = t[c].astype(np.int16)
    return t
