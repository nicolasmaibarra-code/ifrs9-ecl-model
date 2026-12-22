"""Pipeline reproducible: del Parquet de ingesta a la ECL por préstamo, sin ejecutar los notebooks.

Corre en orden los pasos que en los notebooks 01 a 08 escriben archivos, con las decisiones
ya tomadas (variables elegidas, ventanas de calibración, umbrales). Lo exploratorio (gráficos,
comparaciones, sensibilidades) queda en los notebooks.

Uso, desde la raíz del repo::

    python -m ecl.pipeline                      # escribe en data/pipeline y compara con data/processed
    python -m ecl.pipeline --salida data/processed --sin-verificar
    python -m ecl.pipeline --desde staging      # retoma desde un paso, con los anteriores ya escritos

Cada paso registra su duración y un resumen en ``pipeline.log``, dentro de la carpeta de salida.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import duckdb
import numpy as np
import pandas as pd

from ecl.config import DATA_PROCESSED, LOANS_PARQUET, RAIZ

log = logging.getLogger("ecl.pipeline")

# ---------------------------------------------------------------- decisiones fijas

# Notebook 02: variables que quedaron en la logística, en el orden del modelo guardado.
VARIABLES_PD12M = [
    "acc_open_past_24mths", "fico_medio", "mths_since_recent_inq", "inq_last_6mths", "mo_sin_rcnt_tl", "purpose", "dti",
    "mo_sin_old_rev_tl_op", "tot_hi_cred_lim", "home_ownership", "verification_status", "monto_sobre_ingreso", "term",
    "mths_since_recent_bc", "mo_sin_old_il_acct", "revol_bal", "bc_util", "emp_length",
]
# Notebook 02, decisión de Nico del 20/12/2026: nivel PIT con la tasa de 2017-04 a 2018-03.
INICIO_VENTANA_PIT = pd.Timestamp("2017-04-01")
# Notebook 04: selección forward con validación temporal; fractional logit (Nico, 20/12/2026).
VARIABLES_LGD = ["tot_hi_cred_lim", "term", "num_actv_bc_tl", "annual_inc"]
# Notebook 07: satélite con desempleo y tendencia, desde 2008 (Nico, 22/12/2026).
VARIABLES_SATELITE = ["u12", "tendencia"]
DESDE_SATELITE = "2008-01-01"
# Notebook 08: cohortes cerradas de último pago (mayo a octubre de 2018) para el flujo de charge offs.
MESES_COHORTES_CERRADAS = (5, 10)

PASOS = ("desarrollo", "pd_12m", "pd_lifetime", "lgd", "ead", "staging", "forward_looking", "ecl")


@dataclass(frozen=True)
class Rutas:
    """Archivos que lee y escribe el pipeline. ``salida`` reemplaza a ``data/processed``."""

    salida: Path
    loans: Path = LOANS_PARQUET

    def __post_init__(self):
        object.__setattr__(self, "salida", Path(self.salida))
        object.__setattr__(self, "loans", Path(self.loans))

    def __getattr__(self, nombre: str) -> Path:
        archivos = {
            "loans_dev": "loans_dev.parquet", "base_pd12m": "pd12m_base.parquet", "pd12m": "pd12m_modelo.json",
            "pd12m_pit": "pd12m_modelo_pit.json", "eventos": "pd_lifetime_eventos.parquet",
            "hazards": "pd_lifetime_hazards.parquet", "cortes": "pd_lifetime_cortes.json", "base_lgd": "lgd_base.parquet",
            "lgd": "lgd_modelo.json", "lgd_pit": "lgd_modelo_pit.json", "ead_prestamos": "ead_prestamos.parquet",
            "ead_perfil": "ead_perfil.parquet", "staging": "staging.parquet", "satelite": "satelite.json",
            "escenarios_pd": "escenarios_pd.parquet", "ecl_prestamo": "ecl_prestamo.parquet",
        }
        if nombre not in archivos:
            raise AttributeError(nombre)
        return self.salida / archivos[nombre]


def _rp(ruta: Path) -> str:
    return "read_parquet('" + Path(ruta).as_posix().replace("'", "''") + "')"


def _conexion(memoria: str = "2.5GB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memoria}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def _fecha_reporte(con, r: Rutas) -> date:
    from ecl.data.cohortes import obtener_fecha_reporte

    return obtener_fecha_reporte(con, r.loans)


# ------------------------------------------------------------------------- pasos


def paso_desarrollo(con, r: Rutas) -> dict:
    """Notebook 01: préstamos de desarrollo con default, fecha de default y cohortes."""
    from ecl.data import cohortes as K

    n = K.guardar_prestamos_dev(con, r.loans, r.loans_dev, _fecha_reporte(con, r))
    return {"prestamos": n}


def paso_pd_12m(con, r: Rutas) -> dict:
    """Notebook 02: binning WOE y logística en train; nivel PIT con la tasa reciente."""
    from ecl.models import pd_12m as M

    M.guardar_base(con, r.loans_dev, r.base_pd12m)
    base = _rp(r.base_pd12m)
    binnings = {}
    for v in VARIABLES_PD12M:
        d = con.execute(f'SELECT "{v}" AS x, {M.TARGET} AS y FROM {base} WHERE muestra = ?', ["train"]).df()
        binnings[v] = M.ajustar_binning(d.x, d.y, v, M.es_categorica(v))

    def cargar(muestra):
        cols = ", ".join(f'"{v}"' for v in VARIABLES_PD12M)
        return con.execute(f"SELECT {M.TARGET} AS y, issue_d, {cols} FROM {base} WHERE muestra = ? ORDER BY id", [muestra]).df()

    d = cargar("train")
    woe = pd.DataFrame({v: binnings[v].transformar(d[v]) for v in VARIABLES_PD12M})
    res, fuera = M.ajustar_logistica(woe, d.y.to_numpy())
    if fuera:
        raise RuntimeError(f"La logística descartó variables que el notebook 02 había dejado: {fuera}")
    modelo = M.ModeloPD(
        intercepto=float(res.params["const"]), coeficientes={v: float(res.params[v]) for v in VARIABLES_PD12M},
        binnings=binnings, info={"target": M.TARGET, "desarrollo": f"{M.INICIO_DESARROLLO} a 2015-12", "n_train": len(d),
                                 "tasa_train": float(d.y.mean()), "recalibrado": False})
    modelo.guardar(r.pd12m)
    del d, woe

    oot = cargar("oot")
    reciente = oot[oot.issue_d >= INICIO_VENTANA_PIT]
    p = modelo.predecir(reciente)
    delta = M.ajuste_intercepto(p, reciente.y.mean())
    pit = modelo.recalibrar(delta, ventana_calibracion="2017-04 a 2018-03", tasa_objetivo=float(reciente.y.mean()),
                            decision="Nico, 2026-12-20")
    pit.guardar(r.pd12m_pit)
    auc = M.discriminacion(oot.y, modelo.predecir(oot))["auc"]
    return {"variables": len(VARIABLES_PD12M), "gini_oot": round(2 * auc - 1, 4), "ajuste_intercepto": round(delta, 4)}


def paso_pd_lifetime(con, r: Rutas) -> dict:
    """Notebook 03: deciles, hazards de default y prepago por plazo, escala PIT con reversión."""
    from ecl.models import pd_lifetime as L
    from ecl.models.pd_12m import ModeloPD

    cortes = L.guardar_eventos(con, ModeloPD.cargar(r.pd12m_pit), r.loans_dev, r.eventos)
    r.cortes.write_text(json.dumps([float(c) for c in cortes]))
    ev = _rp(r.eventos)
    tab = L.tabla_exposicion(con, ev)
    haz, _ = L.ajustar_hazards(tab, "default")
    haz, _ = L.ajustar_hazards(haz, "prepago")
    pd12 = con.execute(f"""SELECT CAST(term AS INTEGER) AS plazo, CAST(decil AS INTEGER) AS decil, AVG(pd12) AS pd12
                           FROM {ev} GROUP BY ALL""").df().set_index(["plazo", "decil"]).pd12
    ajuste_lp, tasa_lp = L.ajuste_largo_plazo(con, ev)
    pd12_lp = con.execute(f"""SELECT CAST(term AS INTEGER) AS plazo, CAST(decil AS INTEGER) AS decil,
                                     AVG(1 / (1 + (1 - pd12) / pd12 * EXP(-({ajuste_lp})))) AS pd12_lp
                              FROM {ev} GROUP BY ALL""").df().set_index(["plazo", "decil"]).pd12_lp
    haz = L.escalar_pit(haz, pd12, pd12_lp)
    haz.to_parquet(r.hazards, index=False)
    return {"celdas": len(tab), "filas_hazards": len(haz), "tasa_largo_plazo": round(tasa_lp, 5)}


def paso_lgd(con, r: Rutas) -> dict:
    """Notebook 04: base de charge offs, fractional logit y nivel de las cosechas 2015-2016."""
    from ecl.models import lgd as G

    base = G.guardar_base(con, r.loans_dev, r.eventos, r.base_lgd)
    comp = base[base.completa]
    dev, test = comp[comp.muestra == "desarrollo"], comp[comp.muestra == "test"]
    modelo = G.ModeloLGD.ajustar(dev, VARIABLES_LGD, desarrollo="cosechas 2012 a 2014", ventana_minima=G.VENTANA_MINIMA,
                                 meses_descuento=G.MESES_DESCUENTO, decision="Fractional logit, Nico, 2026-12-20")
    modelo.guardar(r.lgd)
    objetivo = float(np.average(test.lgd, weights=test.ead))
    delta = G.ajuste_intercepto(modelo.predecir(test), objetivo, test.ead)
    modelo.recalibrar(delta, ventana_calibracion="cosechas 2015 y 2016", lgd_objetivo=objetivo,
                      decision_nivel="Nico, 2026-12-21").guardar(r.lgd_pit)
    return {"defaults": len(base), "desarrollo": len(dev), "test": len(test), "lgd_objetivo": round(objetivo, 4)}


def paso_ead(con, r: Rutas) -> dict:
    """Notebook 05: préstamos vivos y perfil de saldo por mes futuro, con 4 cuotas impagas."""
    from ecl.models import ead as D

    D.guardar_prestamos(con, r.loans_dev, r.ead_prestamos)
    D.guardar_perfil(con, r.ead_prestamos, r.ead_perfil)
    n, ids = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT id) FROM {_rp(r.ead_perfil)}").fetchone()
    return {"filas_perfil": n, "prestamos": ids}


def paso_staging(con, r: Rutas) -> dict:
    """Notebook 06: FICO actual, PD de originación y actual, SICR y stage (método c)."""
    from ecl import staging as T
    from ecl.models import pd_12m as M

    cartera = T.cargar_cartera(con, r.loans_dev, r.eventos)
    haz = pd.read_parquet(r.hazards)
    modelo = M.ModeloPD.cargar(r.pd12m_pit)
    cortes = json.loads(r.cortes.read_text(encoding="utf-8"))
    base = con.execute(f"SELECT * FROM {_rp(r.base_pd12m)} WHERE muestra <> 'oot'").df()
    pend = {"delta_originacion": T.pendiente_originacion(base, modelo), "delta_mora": T.pendiente_mora_temprana(cartera)}
    del base
    gc.collect()
    st = T.calcular_staging(cartera, haz, modelo, cortes, pend)
    T.guardar_staging(con, st, r.staging)
    return {"prestamos": len(st), **{f"stage_{k}": int(v) for k, v in st.stage.value_counts().sort_index().items()},
            "pendiente_mora": round(pend["delta_mora"], 5)}


def paso_forward_looking(con, r: Rutas) -> dict:
    """Notebook 07: satélite de desempleo y PD marginal por escenario de la Fed."""
    from ecl.models import pd_12m as M
    from ecl.models import satelite as F

    u = F.desempleo_trimestral()
    trim = F.variables_macro(F.tasa_por_trimestre(con, M.ModeloPD.cargar(r.pd12m_pit), origen=r.loans_dev), u)
    sat = F.ajustar(trim, VARIABLES_SATELITE, DESDE_SATELITE)
    q = pd.to_datetime(trim.trimestre)
    loyo = {a: F.ajustar(trim[q.dt.year != a], VARIABLES_SATELITE, DESDE_SATELITE).beta for a in range(2008, 2019)}
    r.satelite.write_text(json.dumps({**sat.__dict__, "beta_sin_un_anio": loyo}, ensure_ascii=False, indent=1), encoding="utf-8")
    fac = F.factores_mensuales(F.desempleo_escenarios(), sat.beta, sat.u_calibracion)
    tab = F.tabla_escenarios(pd.read_parquet(r.hazards), fac)
    tab.to_parquet(r.escenarios_pd, index=False)
    return {"beta": round(sat.beta, 4), "u_calibracion": round(sat.u_calibracion, 3), "filas_escenarios": len(tab)}


def paso_ecl(con, r: Rutas) -> dict:
    """Notebook 08: ECL por préstamo y escenario con la PD actualizada por FICO y la cura de Stage 3."""
    from ecl import motor as E
    from ecl import staging as T
    from ecl.models import lgd as G
    from ecl.models import satelite as F
    from ecl.models.pd_12m import sql_variables

    st = pd.read_parquet(r.staging)
    modelo_lgd = G.ModeloLGD.cargar(r.lgd_pit)
    v = con.execute(f"""SELECT id, int_rate / 1200 AS tasa_contrato, last_pymnt_d, {sql_variables(modelo_lgd.variables)}
                        FROM {_rp(r.loans_dev)} WHERE id IN (SELECT id FROM {_rp(r.staging)})""").df()
    c = st.merge(v, on="id", how="left").merge(pd.read_parquet(r.ead_prestamos, columns=["id", "tasa"]), on="id", how="left")
    c["tasa"] = c.tasa.fillna(c.tasa_contrato)  # los 40 en Default no están en la base de EAD
    c["lgd"] = modelo_lgd.predecir(c)
    c["meses_sin_default"] = E.meses_sin_default(c.estado)
    fecha = pd.Timestamp(_fecha_reporte(con, r))
    c["meses_ultimo_pago"] = E.meses_desde_ultimo_pago(c.last_pymnt_d, fecha)

    # PD actualizada por el cambio de FICO (método c), por escenario y con reemplazo.
    sat = json.loads(r.satelite.read_text(encoding="utf-8"))
    curvas = E.curvas_escenario(F.factores_mensuales(F.desempleo_escenarios(), sat["coeficientes"]["u12"], sat["u_calibracion"]))
    pendiente = T.pendiente_mora_temprana(c)
    c["desplazamiento"] = (np.round(pendiente * c.delta_fico.fillna(0) / 0.1) / 10).astype(np.float32)
    td = E.tabla_pd_desplazada(pd.read_parquet(r.hazards), curvas,
                               np.sort(c.loc[c.stage != 3, "desplazamiento"].unique()).astype(float))
    E.agregar_ponderado(td)
    td["desplazamiento"] = td.desplazamiento.astype(np.float32)

    # Stage 3: P(charge off | 31-120) por meses desde el último pago.
    co = con.execute(f"""SELECT DATE_DIFF('month', last_pymnt_d, DATE '{fecha:%Y-%m-%d}') AS meses,
                                COUNT(*) FILTER (WHERE es_default) AS charge_off,
                                COUNT(*) FILTER (WHERE loan_status_base = 'Late (31-120 days)') AS mora_31_120,
                                COUNT(*) FILTER (WHERE loan_status_base IN ('Late (16-30 days)', 'In Grace Period')) AS mora_temprana
                         FROM {_rp(r.loans_dev)} WHERE last_pymnt_d >= DATE '{fecha.year - 1}-01-01' GROUP BY 1 ORDER BY 1""").df()
    lo, hi = MESES_COHORTES_CERRADAS
    flujo = co[(co.meses >= lo) & (co.meses <= hi)].charge_off.mean()
    tasas = E.tasa_charge_off(co, flujo)
    c["pd_stage_3"] = np.where(c.stage == 3, E.pd_stage_3(c.estado, c.meses_ultimo_pago, tasas), np.nan)

    viva = c[c.stage != 3]
    sa = E.sumas_descontadas(con, r.ead_perfil, viva, td, list(E.ESCENARIOS), ("ead",), claves_extra=["desplazamiento"])
    del td
    gc.collect()
    for n in E.ESCENARIOS:
        c[f"ecl_{n}"] = E.ecl_cartera(c, sa, c.lgd, n, pd_stage_3=c.pd_stage_3)
    salida = c[["id", "stage", "motivo", "estado", "plazo", "grade", "out_prncp", "lgd", "desplazamiento", "pd_stage_3",
                *[f"ecl_{n}" for n in E.ESCENARIOS]]].rename(columns={"out_prncp": "saldo"})
    salida.to_parquet(r.ecl_prestamo, index=False)
    return {"prestamos": len(salida), "ecl_ponderada_musd": round(salida.ecl_ponderado.sum() / 1e6, 2),
            "cobertura": round(salida.ecl_ponderado.sum() / salida.saldo.sum(), 5), "flujo_charge_off": round(flujo, 1)}


FUNCIONES: dict[str, Callable[[duckdb.DuckDBPyConnection, Rutas], dict]] = {
    "desarrollo": paso_desarrollo, "pd_12m": paso_pd_12m, "pd_lifetime": paso_pd_lifetime, "lgd": paso_lgd,
    "ead": paso_ead, "staging": paso_staging, "forward_looking": paso_forward_looking, "ecl": paso_ecl,
}


# ------------------------------------------------------------------- orquestación


def pasos_a_correr(desde: str | None = None, hasta: str | None = None) -> list[str]:
    for p in (desde, hasta):
        if p is not None and p not in PASOS:
            raise ValueError(f"Paso desconocido: {p}. Pasos: {', '.join(PASOS)}")
    i = PASOS.index(desde) if desde else 0
    j = PASOS.index(hasta) + 1 if hasta else len(PASOS)
    if i >= j:
        raise ValueError("'desde' tiene que ser anterior o igual a 'hasta'")
    return list(PASOS[i:j])


def correr(rutas: Rutas, desde: str | None = None, hasta: str | None = None,
           funciones: dict[str, Callable] | None = None, memoria: str = "2.5GB") -> pd.DataFrame:
    """Corre los pasos en orden y devuelve una tabla con la duración y el resumen de cada uno."""
    funciones = funciones or FUNCIONES
    rutas.salida.mkdir(parents=True, exist_ok=True)
    if not rutas.loans.exists():
        raise FileNotFoundError(f"No está el Parquet de ingesta ({rutas.loans}). Correr antes: python -m ecl.data.build_parquet")
    filas = []
    for paso in pasos_a_correr(desde, hasta):
        log.info("Paso %s: empieza", paso)
        t0 = time.perf_counter()
        con = _conexion(memoria)
        try:
            resumen = funciones[paso](con, rutas) or {}
        finally:
            con.close()
            gc.collect()
        seg = time.perf_counter() - t0
        log.info("Paso %s: listo en %.1f s. %s", paso, seg, json.dumps(resumen, ensure_ascii=False, default=str))
        filas.append({"paso": paso, "segundos": round(seg, 1), **{"resumen": resumen}})
    return pd.DataFrame(filas)


def verificar(rutas: Rutas, referencia: Path = DATA_PROCESSED) -> pd.DataFrame:
    """Compara las salidas del pipeline con las de los notebooks (``data/processed``)."""
    ref = Rutas(referencia)
    filas = []

    def agregar(nombre, valor, esperado, tol):
        filas.append({"chequeo": nombre, "pipeline": valor, "notebooks": esperado, "coincide": bool(abs(valor - esperado) <= tol)})

    for archivo in ("pd12m_pit", "lgd_pit"):
        a, b = (json.loads(getattr(x, archivo).read_text(encoding="utf-8")) for x in (rutas, ref))
        ca = a["coeficientes"] if archivo == "lgd_pit" else {"const": a["intercepto"], **a["coeficientes"]}
        cb = b["coeficientes"] if archivo == "lgd_pit" else {"const": b["intercepto"], **b["coeficientes"]}
        agregar(f"{archivo}: diferencia máxima de coeficientes", max(abs(ca[k] - cb[k]) for k in cb), 0.0, 1e-9)
    ha, hb = pd.read_parquet(rutas.hazards), pd.read_parquet(ref.hazards)
    agregar("hazards: diferencia máxima de PD acumulada", float((ha.pd_acumulada - hb.pd_acumulada).abs().max()), 0.0, 1e-12)
    sa, sb = (json.loads(x.satelite.read_text(encoding="utf-8")) for x in (rutas, ref))
    agregar("satélite: beta", sa["coeficientes"]["u12"], sb["coeficientes"]["u12"], 1e-12)
    st = pd.read_parquet(rutas.staging, columns=["id", "stage"]).merge(
        pd.read_parquet(ref.staging, columns=["id", "stage"]), on="id", how="outer", suffixes=("", "_ref"))
    agregar("staging: préstamos con stage distinto", float((st.stage != st.stage_ref).sum()), 0.0, 0)
    ea, eb = pd.read_parquet(rutas.ecl_prestamo), pd.read_parquet(ref.ecl_prestamo)
    e = ea.merge(eb, on="id", how="outer", suffixes=("", "_ref"))
    agregar("ECL: préstamos", float(len(ea)), float(len(eb)), 0)
    agregar("ECL ponderada, USD", float(ea.ecl_ponderado.sum()), float(eb.ecl_ponderado.sum()), 1.0)
    agregar("ECL: diferencia máxima por préstamo, USD", float((e.ecl_ponderado - e.ecl_ponderado_ref).abs().max()), 0.0, 1e-3)
    return pd.DataFrame(filas)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--salida", type=Path, default=RAIZ / "data" / "pipeline", help="Carpeta de salida (por defecto data/pipeline)")
    p.add_argument("--loans", type=Path, default=LOANS_PARQUET, help="Parquet de la ingesta")
    p.add_argument("--desde", choices=PASOS)
    p.add_argument("--hasta", choices=PASOS)
    p.add_argument("--memoria", default="2.5GB", help="Límite de memoria de DuckDB")
    p.add_argument("--sin-verificar", action="store_true", help="No comparar con data/processed")
    a = p.parse_args(argv)

    rutas = Rutas(a.salida, a.loans)
    rutas.salida.mkdir(parents=True, exist_ok=True)
    formato = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(rutas.salida / "pipeline.log", encoding="utf-8")):
        h.setFormatter(formato)
        log.addHandler(h)
    log.setLevel(logging.INFO)

    t0 = time.perf_counter()
    tiempos = correr(rutas, a.desde, a.hasta, memoria=a.memoria)
    log.info("Pipeline completo en %.1f min. Por paso (s): %s", (time.perf_counter() - t0) / 60,
             ", ".join(f"{p} {s}" for p, s in zip(tiempos.paso, tiempos.segundos)))
    if not a.sin_verificar and rutas.salida.resolve() != DATA_PROCESSED.resolve() and (a.hasta in (None, "ecl")):
        v = verificar(rutas)
        log.info("Verificación contra data/processed:\n%s", v.to_string(index=False))
        if not v.coincide.all():
            raise SystemExit("El pipeline no reproduce las salidas de los notebooks")


if __name__ == "__main__":
    main()
