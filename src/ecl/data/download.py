"""Descarga del dataset de Lending Club desde Kaggle con ``kagglehub``.

Requiere un token de Kaggle en ``~/.kaggle/access_token`` o en la variable de
entorno ``KAGGLE_API_TOKEN`` (también sirve el ``kaggle.json`` del formato
anterior). Ver la sección "Credenciales de Kaggle" del README.

Uso::

    python -m ecl.data.download
"""

from __future__ import annotations

from pathlib import Path

from ecl.config import KAGGLE_HANDLE, PATRON_ACEPTADOS


def localizar_aceptados(carpeta: Path) -> Path:
    """Busca el CSV de préstamos aceptados dentro de la carpeta descargada."""
    candidatos = sorted(p for p in Path(carpeta).rglob(PATRON_ACEPTADOS) if p.is_file())
    if not candidatos:
        raise FileNotFoundError(
            f"No se encontró {PATRON_ACEPTADOS} en {carpeta}. "
            "Revisá que la descarga de Kaggle haya terminado."
        )
    # Si conviven el .csv y el .csv.gz, DuckDB lee cualquiera: se prefiere el comprimido.
    candidatos.sort(key=lambda p: (not p.name.endswith(".gz"), p.name))
    return candidatos[0]


def descargar() -> Path:
    """Descarga (o reutiliza la caché de) el dataset y devuelve el CSV de aceptados."""
    import kagglehub  # import diferido: no hace falta para los tests

    carpeta = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    return localizar_aceptados(carpeta)


if __name__ == "__main__":
    print(descargar())
