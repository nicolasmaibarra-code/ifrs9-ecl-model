# Pérdida esperada (ECL) bajo IFRS 9 — Lending Club

Modelo de pérdida crediticia esperada según la sección 5.5 de IFRS 9 sobre la cartera completa de Lending Club (2,26 M préstamos de consumo, 2007 a 2018Q4). Arma la cadena completa que usa un área de riesgo de crédito para calcular provisiones: staging con criterio SICR, PD a 12 meses y lifetime, LGD, EAD, ajuste forward-looking con escenarios macro y el motor que calcula la ECL descontada y ponderada por escenario.

$$
\text{ECL} = \sum_{s} w_s \sum_{t=1}^{T} PD^{marg}_{t,s} \cdot LGD_{t,s} \cdot EAD_t \cdot (1 + EIR)^{-t}
$$

con $T = 12$ meses en Stage 1 y el plazo remanente en Stages 2 y 3.

> Estado: en construcción. Esta versión trae la estructura del repo y la ingesta de datos.

## Alcance

| Incluye | No incluye |
| --- | --- |
| Staging 1/2/3 con SICR cuantitativo (cambio de PD lifetime) y backstop de 30 días | Capital regulatorio Basilea / IRB y RWA |
| PD 12m (scorecard WOE + logística) y PD lifetime (hazard en tiempo discreto) | Stress test regulatorio completo |
| LGD realizada sobre préstamos charged off | Evaluación individual de Stage 3 y activos POCI |
| EAD por amortización contractual con ajuste por prepago | Modificaciones contractuales y reject inference |
| Forward-looking con tres escenarios ponderados | Overlays de gestión (solo se mencionan) |

## Etapas

1. Datos y definición de default — ingesta, diccionario de columnas, cohortes y censura.
2. PD 12 meses — scorecard WOE/IV, validación out-of-time, calibración.
3. PD lifetime — estructura temporal de PD marginal con prepago como riesgo competidor.
4. LGD — recuperos post charge-off.
5. EAD — saldo contractual por anuidad.
6. Staging y SICR.
7. Forward-looking — modelo satélite contra desempleo y escenarios.
8. Motor ECL — por préstamo, por stage y por escenario.
9. Validación y documentación.

## Estructura

```
ifrs9-ecl-model/
├── data/                 # no se versiona
│   ├── raw/
│   ├── interim/          # loans.parquet (salida de la ingesta)
│   └── processed/
├── notebooks/            # un notebook por etapa, formato tesina
├── reports/              # schema_check.csv y tablas de resultados
├── src/ecl/
│   ├── config.py         # rutas y parámetros
│   └── data/
│       ├── columns.py    # diccionario de columnas por rol (anti-leakage)
│       ├── download.py   # descarga con kagglehub
│       └── build_parquet.py  # CSV -> Parquet tipado con DuckDB
└── tests/
```

## Cómo correrlo

### 1. Credenciales de Kaggle

En [kaggle.com/settings/api](https://www.kaggle.com/settings/api), "Create New Token" muestra un código. kagglehub lo lee de cualquiera de estos lugares ([documentación](https://github.com/Kaggle/kagglehub#authenticate)):

- Archivo `~/.kaggle/access_token` (en Windows, `C:\Users\<usuario>\.kaggle\access_token`, sin extensión). Desde PowerShell:

  ```powershell
  New-Item -ItemType Directory -Force "$HOME\.kaggle" | Out-Null
  Set-Content -NoNewline -Path "$HOME\.kaggle\access_token" -Value "TU_TOKEN"
  ```

- Variable de entorno `KAGGLE_API_TOKEN`, o un *secret* de Colab con ese nombre.
- Formato anterior: "Create Legacy API Key" descarga un `kaggle.json`, que va en `~/.kaggle/kaggle.json`.

Con 8 GB de RAM la ingesta completa anda con `--memory-limit 4GB` y tarda un par de minutos.

### 2. Instalar e ingerir

```bash
git clone https://github.com/nicolasmaibarra-code/ifrs9-ecl-model.git
cd ifrs9-ecl-model
pip install -e ".[modelado,dev]"
python -m ecl.data.build_parquet --memory-limit 4GB
```

La primera vez descarga el dataset (más de 1 GB) y escribe `data/interim/loans.parquet` y `reports/schema_check.csv`. Si ya tenés el CSV descargado: `python -m ecl.data.build_parquet --csv ruta/al/accepted_2007_to_2018Q4.csv.gz`.

En Colab:

```python
!git clone https://github.com/nicolasmaibarra-code/ifrs9-ecl-model.git
%cd ifrs9-ecl-model
!pip install -q -e ".[modelado]"
!python -m ecl.data.build_parquet --memory-limit 8GB
```

### 3. Tests

```bash
pytest
```

## Diccionario de columnas

`src/ecl/data/columns.py` clasifica cada columna según cuándo se observa:

- **originación**: lo que se sabía al otorgar el préstamo. Única fuente de features de la PD de originación.
- **comportamiento**: estado a la fecha de reporte (mora, FICO actualizado, hardship). Insumo del staging.
- **resultado**: pagos, recuperos y acuerdos posteriores. Insumo del target, la LGD y la EAD.

Separarlas evita el error más común con Lending Club: entrenar la PD con `total_pymnt`, `recoveries` o `last_fico_range_*`, que ya contienen el resultado y dan AUC cercanos a 1.

## Limitaciones conocidas

- El CSV de Kaggle es una foto a una fecha y no trae historia mensual de pagos. La fecha de default se estima a partir de `last_pymnt_d` y el staging usa el estado de mora y el FICO de esa foto. Es una aproximación a lo que haría un banco con su historia mensual.
- Lending Club es una plataforma P2P de Estados Unidos: sirve como cartera de consumo de referencia, no representa a un banco argentino bajo normas BCRA.
- El período cubre un solo ciclo económico, con poco volumen antes de 2012, lo que limita el modelo satélite macro.

## Referencias

- IFRS 9 *Financial Instruments*, sección 5.5 (Impairment): [ifrs.org](https://www.ifrs.org/issued-standards/list-of-standards/ifrs-9-financial-instruments/)
- Dataset: [Lending Club en Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
