# Pérdida esperada (ECL) bajo IFRS 9 — Lending Club

Un modelo completo de **pérdida crediticia esperada** según la sección 5.5 de IFRS 9, construido sobre 2,26 millones de préstamos de consumo de Lending Club (2007 a 2018). Cubre la cadena entera que usa un área de riesgo de crédito para calcular provisiones:

- staging con criterio SICR;
- PD a 12 meses y lifetime;
- LGD;
- EAD;
- ajuste forward-looking con escenarios macro;
- motor que calcula la ECL descontada y ponderada por escenario;
- validación con semáforo y registro de riesgos de modelo.

$$
\text{ECL} = \sum_{s} w_s \sum_{t=1}^{T} PD^{marg}_{t,s} \cdot LGD \cdot EAD_t \cdot (1 + r)^{-t}
$$

$T$ es 12 meses en Stage 1 y el plazo remanente en Stage 2. En Stage 3, la ECL es la probabilidad de charge off por el saldo y por la LGD.

La estructura es la misma que la del pricing actuarial frecuencia-severidad: la PD es la frecuencia, LGD × EAD es la severidad y la ECL, la prima pura de la cartera.

## Resultado principal

ECL a marzo de 2019, con escenarios de la Fed de febrero de 2019 ponderados 60/30/10:

| Stage | Préstamos | Saldo (USD M) | ECL (USD M) | Cobertura |
|---|---|---|---|---|
| 1 | 796.728 | 8.510,5 | 462,1 | 5,43 % |
| 2 | 89.695 | 755,2 | 212,0 | 28,07 % |
| 3 | 21.481 | 244,6 | 196,2 | 80,20 % |
| **Total** | **907.904** | **9.510,4** | **870,3** | **9,15 %** |

| Escenario | Base | Adverso | Severamente adverso | Ponderado |
|---|---|---|---|---|
| ECL (USD M) | 766,1 | 970,3 | 1.195,4 | 870,3 |
| Cobertura | 8,06 % | 10,20 % | 12,57 % | 9,15 % |

- **Referencia externa.** La cobertura de Stage 1 y 2, de 7,3 %, no se compara de forma directa con el 6,4 % que provisionaba LendingClub como banco en 2021 sobre sus préstamos de consumo: CECL provisiona la pérdida de por vida de toda la cartera, y acá el Stage 1 es a 12 meses. Son, además, otra cartera y otra época.
- **Validación.** EAD en verde y el resto de los componentes en amarillo (notebook 09). El amarillo de la LGD se mide después de recalibrarla sobre el test; antes, su error era apenas mayor que el de una constante. El nivel de la ECL no tiene validación independiente fuera de tiempo.
- **Reproducibilidad.** El pipeline reproduce la ECL al centavo en unos 3 minutos.

## Arquitectura

```
ifrs9-ecl-model/
├── data/                     # no se versiona
│   ├── raw/                  # CSV de Kaggle
│   ├── external/             # escenarios de la Fed y desempleo de FRED
│   ├── interim/              # loans.parquet (ingesta)
│   ├── processed/            # salidas de los notebooks
│   └── pipeline/             # salidas del pipeline reproducible
├── docs/
│   └── documentacion_modelo.md
├── notebooks/                # un notebook por etapa, 01 a 09
├── src/ecl/
│   ├── config.py             # rutas
│   ├── data/                 # ingesta, diccionario de columnas, cohortes, macro
│   ├── models/               # pd_12m, pd_lifetime, lgd, ead, satelite
│   ├── staging.py            # SICR y stages
│   ├── motor.py              # motor de ECL
│   └── pipeline.py           # de la ingesta a la ECL, sin notebooks
└── tests/
```

```mermaid
flowchart LR
    CSV[CSV de Lending Club] --> ING[loans.parquet]
    ING --> DEV[loans_dev.parquet<br/>default y cohortes]
    DEV --> PD12[PD 12m<br/>scorecard WOE + PIT]
    PD12 --> PDL[PD lifetime<br/>hazards y reversión]
    DEV --> LGD[LGD<br/>fractional logit]
    DEV --> EAD[EAD<br/>4 cuotas impagas]
    PDL --> STG[Staging<br/>SICR con FICO actual]
    FED[Escenarios Fed y FRED] --> FL[Satélite y PD<br/>por escenario]
    PDL --> FL
    STG --> ECL[Motor de ECL]
    FL --> ECL
    LGD --> ECL
    EAD --> ECL
    ECL --> OUT[ecl_prestamo.parquet]
```

## Cómo reproducirlo en Windows

Requisitos: Python 3.10 o superior, unos 8 GB de RAM y 5 GB de disco.

**1. Entorno**

```powershell
git clone https://github.com/nicolasmaibarra-code/ifrs9-ecl-model.git
cd ifrs9-ecl-model
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[modelado,dev]"
```

**2. Token de Kaggle**

En [kaggle.com/settings/api](https://www.kaggle.com/settings/api), "Create New Token" muestra un código. Guardalo en `%USERPROFILE%\.kaggle\access_token`, sin extensión. Desde PowerShell, reemplazando `TU_TOKEN`:

```powershell
New-Item -ItemType Directory -Force "$HOME\.kaggle" | Out-Null
Set-Content -NoNewline -Path "$HOME\.kaggle\access_token" -Value "TU_TOKEN"
```

También sirve la variable de entorno `KAGGLE_API_TOKEN`.

**3. Ingesta**

Descarga el dataset (más de 1 GB) y escribe `data/interim/loans.parquet`:

```powershell
python -m ecl.data.build_parquet --memory-limit 4GB
```

**4. Datos macro**

Escenarios de la Fed de 2019 y desempleo de FRED:

```powershell
python -c "from ecl.data import macro; macro.descargar()"
```

**5. Pipeline**

Corre de punta a punta y deja un log con los tiempos de cada paso en `pipeline.log`, dentro de la carpeta de salida:

```powershell
python -m ecl.pipeline --salida data/processed --sin-verificar
```

Con `--desde staging` se retoma desde un paso. Sin `--salida`, escribe en `data/pipeline` y verifica contra `data/processed`.

**6. Tests**

```powershell
pytest
```

## Notebooks

Cada notebook tiene formato de tesina: introducción, teoría antes de cada bloque de código, decisiones fechadas y conclusiones.

| Notebook | Contenido |
|---|---|
| `01_default_y_cohortes` | Definición de default, fecha estimada, censura y cohortes |
| `02_pd_12m` | Scorecard WOE y logística, validación OOT, recalibración PIT |
| `03_pd_lifetime` | Hazards de default y prepago, escala PIT con reversión, backtesting |
| `04_lgd` | LGD realizada, fractional logit, nivel reciente |
| `05_ead` | Amortización, prepago parcial, cuotas impagas |
| `06_staging` | FICO actual, PD actual, SICR, stages |
| `07_forward_looking` | Satélite de desempleo, escenarios de la Fed |
| `08_motor_ecl` | ECL por préstamo, stage y escenario, cura de Stage 3, waterfall, sensibilidades |
| `09_validacion` | Semáforo por componente y registro de riesgos de modelo |

La documentación del modelo, con definiciones, fórmulas, decisiones y resultados, está en [`docs/documentacion_modelo.md`](docs/documentacion_modelo.md).

## Decisiones clave

| Componente | Decisión |
|---|---|
| Default | Charge off, con fecha estimada como último pago + 5 meses |
| PD 12m | Scorecard WOE sin grade ni tasa; nivel PIT con la tasa de 2017-04 a 2018-03 |
| PD lifetime | PIT pleno 12 meses, reversión lineal al nivel largo hasta el mes 36 |
| LGD | Fractional logit, al nivel de las cosechas 2015-2016 |
| EAD | Saldo con 4 cuotas impagas |
| SICR | PD lifetime 2x y 0,5 pp, con FICO actual (pendiente de mora temprana); 16-30 días a Stage 2 |
| Forward-looking | Fed 2019, 60/30/10; β = 0,141; reemplazo por 36 meses |
| Stage 3 | P(charge off) por flujos de mora; cura de 12,8 % en 31-120 días |

## Limitaciones

- **Sin historia mensual.** El dataset es una foto a marzo de 2019: la fecha de default se estima y no hay matriz de migración para validar el staging.
- **Un solo ciclo económico**, sin recesión en la cartera reciente. El satélite macro es frágil.
- **Supuestos que más pesan.** La PD actualizada por FICO se calibró con mora temprana, no con default; es la sensibilidad más grande, con −12,8 %.
- **Tasa de descuento.** Es la del contrato, sin la comisión de originación.

> **Aviso.** Lending Club es una plataforma de préstamos personales de EE.UU. y se usa como **proxy** de una cartera de consumo. No representa a un banco ni a la normativa del BCRA. Los niveles (LGD de 92 %, cobertura de 9 %) no se trasladan a otra entidad: lo transferible es la metodología, que habría que recalibrar con datos propios.

## Referencias

- IFRS 9 *Financial Instruments*, sección 5.5 (Impairment): [ifrs.org](https://www.ifrs.org/issued-standards/list-of-standards/ifrs-9-financial-instruments/)
- Fed, *2019 Supervisory Scenarios* (febrero de 2019).
- Dataset: [Lending Club en Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
