"""Descarga de datos macroeconómicos para el forward-looking.

Fuentes, públicas y sin clave:

- **Escenarios supervisores de la Fed, febrero de 2019**: variables domésticas de los escenarios
  base, adverso y severamente adverso, de Q1:2019 a Q1:2022, y la historia de Q1:2000 a Q4:2018.
  La Fed los publica como tablas HTML (1.A a 4.A), no como CSV:
  https://www.federalreserve.gov/publications/2019-february-supervisory-scenarios.htm
- **FRED**: desempleo mensual (UNRATE), del CSV público de fredgraph.

Uso: ``python -m ecl.data.macro``. Guarda en ``data/external/`` la página original, una tabla por
escenario y la serie de FRED. Los archivos descargados no se versionan.
"""

from __future__ import annotations

import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from ecl.config import DATA_PROCESSED

DATA_EXTERNAL = DATA_PROCESSED.parent / "external"
URL_FED_2019 = "https://www.federalreserve.gov/publications/2019-february-supervisory-scenarios.htm"
URL_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={serie}"

# Id de cada tabla doméstica en la página de la Fed.
TABLAS_FED = {"historia": "xscentable1a", "base": "xscentable2a", "adverso": "xscentable3a", "severo": "xscentable4a"}
ESCENARIOS = ("base", "adverso", "severo")
HORIZONTE = ("2019Q1", "2022Q1")

# Sin Accept, FRED deja la conexión colgada.
_AGENTE = {"User-Agent": "Mozilla/5.0 (compatible; ifrs9-ecl-research)", "Accept": "*/*"}


def _bajar(url: str, intentos: int = 4) -> bytes:
    """Descarga con reintentos: FRED a veces corta la conexión."""
    import time

    for i in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=_AGENTE), timeout=30) as r:
                return r.read()
        except OSError:
            if i == intentos - 1:
                raise
            time.sleep(2 ** (i + 1))


class _Tablas(HTMLParser):
    """Junta las celdas de las tablas cuyo bloque empieza con un id de ``TABLAS_FED``."""

    def __init__(self):
        super().__init__()
        self.tablas: dict[str, list[list[str]]] = {}
        self._actual = self._fila = self._celda = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id") in TABLAS_FED.values():
            self._actual = a["id"]
            self.tablas[self._actual] = []
        elif self._actual and tag == "tr":
            self._fila = []
        elif self._fila is not None and tag in ("td", "th"):
            self._celda = []

    def handle_endtag(self, tag):
        if self._celda is not None and tag in ("td", "th"):
            self._fila.append(" ".join("".join(self._celda).split()))
            self._celda = None
        elif self._fila is not None and tag == "tr":
            self.tablas[self._actual].append(self._fila)
            self._fila = None
        elif self._actual and tag == "table":
            self._actual = None

    def handle_data(self, data):
        if self._celda is not None:
            self._celda.append(data)


def tablas_fed(html: str) -> dict[str, pd.DataFrame]:
    """Tablas domésticas de la página, con la fecha como ``trimestre`` (``2019Q1``)."""
    p = _Tablas()
    p.feed(html)
    salida = {}
    for nombre, id_ in TABLAS_FED.items():
        filas = [f for f in p.tablas.get(id_, []) if f]
        if not filas:
            raise ValueError(f"No se encontró la tabla {id_}")
        datos = [f for f in filas if f[0][:2] in ("Q1", "Q2", "Q3", "Q4")]
        # El encabezado ocupa dos filas: la primera agrupa las últimas columnas bajo un título.
        i = next(k for k, f in enumerate(filas) if f[0].lower() == "date")
        encabezado = filas[i][:-1] + filas[i + 1]
        if {len(f) for f in datos} != {len(encabezado)}:
            raise ValueError(f"La tabla {id_} no tiene el formato esperado")
        encabezado = [c.replace("- ", "") for c in encabezado]
        d = pd.DataFrame(datos, columns=encabezado)
        d.insert(0, "trimestre", d.pop("Date").map(lambda q: f"{q.split()[1]}{q.split()[0]}"))
        salida[nombre] = d.set_index("trimestre").apply(lambda s: pd.to_numeric(s.str.replace(",", ""), errors="coerce")).reset_index()
    return salida


def descargar(destino: Path | str = DATA_EXTERNAL, series_fred: tuple[str, ...] = ("UNRATE",)) -> dict[str, Path]:
    """Baja la página de la Fed y las series de FRED, y guarda los CSV."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    html = _bajar(URL_FED_2019).decode("utf-8")
    rutas = {"pagina": destino / "fed_2019_february_supervisory_scenarios.htm"}
    rutas["pagina"].write_text(html, encoding="utf-8")
    for nombre, t in tablas_fed(html).items():
        if nombre != "historia" and (t.trimestre.iloc[0], t.trimestre.iloc[-1]) != HORIZONTE:
            raise ValueError(f"El escenario {nombre} no cubre {HORIZONTE}")
        rutas[nombre] = destino / f"fed_2019_{nombre}.csv"
        t.to_csv(rutas[nombre], index=False)
    for s in series_fred:
        rutas[s] = destino / f"fred_{s.lower()}.csv"
        rutas[s].write_bytes(_bajar(URL_FRED.format(serie=s)))
    return rutas


def cargar_escenarios(origen: Path | str = DATA_EXTERNAL) -> dict[str, pd.DataFrame]:
    return {n: pd.read_csv(Path(origen) / f"fed_2019_{n}.csv") for n in ("historia", *ESCENARIOS)}


def cargar_fred(serie: str = "UNRATE", origen: Path | str = DATA_EXTERNAL) -> pd.Series:
    """Serie mensual de FRED indexada por fecha."""
    d = pd.read_csv(Path(origen) / f"fred_{serie.lower()}.csv")
    fecha = d.columns[0]
    return pd.Series(pd.to_numeric(d[serie], errors="coerce").to_numpy(), index=pd.to_datetime(d[fecha]), name=serie)


if __name__ == "__main__":
    for k, v in descargar().items():
        print(f"{k}: {v}")
