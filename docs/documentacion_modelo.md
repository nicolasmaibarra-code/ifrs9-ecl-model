# Documentación del modelo de pérdida esperada (ECL) bajo IFRS 9

**Cartera:** préstamos personales de Lending Club (proxy de una cartera de consumo sin garantía).
**Fecha de reporte:** marzo de 2019.
**Versión:** etapa 9, diciembre de 2026.

Este documento describe el modelo de la misma forma en que lo haría la documentación de un banco para su comité de riesgos y para validación. El detalle de cada paso, con las tablas y los gráficos, está en los notebooks `01` a `09`. Cada sección indica cuál consultar.

---

## 1. Alcance y propósito

El modelo estima la **pérdida crediticia esperada** (*expected credit loss*, ECL) de la cartera viva según la sección 5.5 de IFRS 9. El resultado es una ECL por préstamo, por stage y por escenario macroeconómico.

| Incluye | No incluye |
|---|---|
| Staging en tres etapas con SICR cuantitativo y criterios cualitativos | Capital regulatorio (Basilea, IRB) y RWA |
| PD a 12 meses y PD lifetime con prepago como riesgo competidor | Stress test regulatorio completo |
| LGD sobre charge offs | Evaluación individual de Stage 3 y activos POCI |
| EAD con amortización contractual y cuotas impagas | Modificaciones contractuales |
| Forward-looking con tres escenarios ponderados | Overlays de gestión |
| Motor de ECL descontada y ponderada | Reject inference |

**Uso previsto.** Es un modelo de referencia para mostrar la metodología completa de punta a punta. No es un modelo de producción: los parámetros corresponden a un prestamista de EE.UU. y habría que recalibrarlos con datos propios antes de usarlo en una entidad (sección 9).

## 2. Datos

| Fuente | Contenido | Uso |
|---|---|---|
| Lending Club, *accepted 2007 a 2018Q4* (Kaggle) | 2,26 M préstamos con datos de originación, el estado a marzo de 2019, pagos y recuperos | Todos los componentes |
| Fed, escenarios supervisores de febrero de 2019 | Desempleo trimestral, de 2019Q1 a 2022Q1, en los escenarios base, adverso y severamente adverso | Forward-looking |
| FRED, `UNRATE` | Desempleo mensual de EE.UU. | Satélite macro |

**Particularidades del dataset**

- **Es una foto a la fecha de reporte.** No trae la historia mensual de pagos ni de FICO. La fecha de default se reconstruye a partir del último pago.
- **Columnas por rol.** `src/ecl/data/columns.py` separa tres grupos, y la PD de originación solo usa el primero, para evitar *leakage*:
  - **originación**: lo que se conocía al otorgar el préstamo;
  - **comportamiento**: el estado a la fecha de reporte;
  - **resultado**: pagos y recuperos posteriores.
- **Excepciones de política** (*Does not meet the credit policy*). Son anteriores a 2011 y se excluyen del desarrollo (notebook 01).
- **Ingesta.** El CSV se convierte a Parquet tipado con DuckDB (`python -m ecl.data.build_parquet`). Todo el procesamiento pesado corre en DuckDB para funcionar con 8 GB de RAM.

## 3. Definiciones

| Concepto | Definición | Notebook |
|---|---|---|
| **Default (desarrollo)** | Estado *Charged Off* o *Default*. Lending Club da de baja cerca de los 120 días de mora; el charge off es el único evento que el dataset registra de forma completa. | 01 |
| **Fecha de default** | $\min(\text{último pago} + 5 \text{ meses},\ \text{fecha de reporte})$. Coincide con ± 1 mes con la reconstrucción por cuotas pagadas en el 92 % de los casos sin acuerdo de cancelación. | 01 |
| **Cohorte resuelta** | Plazo contractual vencido a la fecha de reporte: $\text{issue\_d} + \text{term} \le$ 2019-03. Se usa para las tasas de default de por vida. | 01 |
| **Target de la PD 12m** | Default con $\text{MOB} \le 12$, en préstamos con 12 meses observados. | 01 |
| **Stage 3** | *Late (31-120 days)* o *Default* a la fecha de reporte. Es más conservador que la presunción de 90 días (B5.5.37), porque la categoría no permite separar 31-90 de 91-120. | 01, 06 |
| **SICR (Stage 2)** | Se cumplen a la vez $PD^{life}_{actual} \ge 2 \cdot PD^{life}_{orig}$ y $PD^{life}_{actual} - PD^{life}_{orig} \ge 0{,}5$ pp, sobre la PD lifetime anualizada en los mismos meses de vida. Además entran a Stage 2 la mora de más de 30 días (backstop), el *hardship* activo y la mora de 16 a 30 días. | 06 |
| **Stage 1** | El resto de la cartera viva con saldo. | 06 |

## 4. Metodología

### 4.1 PD a 12 meses (notebook 02)

Es un scorecard **WOE con regresión logística**:

$$
\text{logit}\, PD_i = \beta_0 + \sum_{j} \beta_j \cdot WOE_j(x_{ij})
$$

**Datos y selección de variables**

- Se desarrolla con las originaciones de 2012 a 2015, con un 70/30 estratificado por target entre train y test. El fuera de tiempo (OOT) son las originaciones de 2016-01 a 2018-03.
- El binning es óptimo (`optbinning`), con tramos monótonos y al menos 5 % de los casos cada uno.
- Variables:
  - entran las de IV ≥ 0,02, después de filtrar por correlación y VIF;
  - en la logística salen las que tienen el signo contrario o un p-valor mayor que 0,01;
  - quedan 18 variables.
- `grade`, `sub_grade`, `int_rate` e `installment` se excluyen porque resumen la opinión de Lending Club sobre el riesgo. El grade queda como benchmark.

**Recalibración point-in-time (PIT)**

$$
PD^{PIT} = \text{logit}^{-1}\left(\text{logit}\, PD + \delta\right)
$$

$\delta = 0{,}326$ iguala la PD media con la tasa observada de 3,22 % de las originaciones de 2017-04 a 2018-03. El ajuste no cambia el ordenamiento: el Gini queda igual.

### 4.2 PD lifetime (notebook 03)

Es un **hazard en tiempo discreto con riesgos competidores** (default y prepago), por plazo (36 y 60 meses) y decil de PD 12m. Cada causa se ajusta con un GLM binomial con splines del MOB. La supervivencia y la PD marginal son:

$$
S_t = \prod_{u \le t} \left(1 - h^D_u - h^P_u\right), \qquad PD^{marg}_t = S_{t-1} \cdot h^D_t
$$

**Escala PIT con reversión.** El hazard de default se multiplica por un factor que lleva la PD a 12 meses a la PIT del notebook 02.

- El factor es pleno los primeros 12 meses.
- Entre los meses 12 y 36 revierte linealmente al nivel de largo plazo: la tasa a 12 meses de 2,91 %, cosechas 2012-01 a 2018-03.
- La PD de un préstamo vivo es condicional a su edad. Los que están al día no pueden defaultear en los 4 meses siguientes, porque la fecha de default es el último pago más 5.

### 4.3 LGD (notebook 04)

Se mide sobre los charge offs desde 2012 con recupero completo, es decir, con 24 meses o más de ventana:

$$
LGD_i = 1 - \frac{(\text{recuperos}_i - \text{costos}_i)\,(1 + r_i/12)^{-12}}{EAD_i}
$$

El recupero se descuenta 12 meses a la tasa del contrato y el resultado se recorta a [0, 1].

**Modelo.** Es un **fractional logit** (quasi-binomial con errores robustos) con cuatro variables, elegidas por selección forward con validación temporal: `tot_hi_cred_lim`, `term`, `num_actv_bc_tl` y `annual_inc`. Se desarrolló con las cosechas 2012-2014 y se llevó al nivel de 2015-2016 con un ajuste de intercepto de 0,193, que lleva la LGD a 92,1 % ponderada por EAD.

### 4.4 EAD (notebook 05)

Es el saldo de capital del cronograma francés, suponiendo que el default llega con **4 cuotas impagas**:

$$
EAD_t = B\left(\max(t - 1 - 4,\ 0)\right), \qquad B(n) = B_0 (1+r)^n - c\, \frac{(1+r)^n - 1}{r}
$$

$B_0$ es el saldo a la fecha de reporte, $r$ la tasa mensual del contrato y $c$ la cuota. La EAD de cada préstamo se proyecta para cada mes hasta su vencimiento. El cronograma puro, con todas las cuotas pagas, queda como sensibilidad.

### 4.5 Staging (notebook 06)

- **PD de originación.** Es la PD lifetime remanente anualizada del segmento al originar, en los mismos meses de vida que le quedan al préstamo.
- **PD actual, método (c).** Desplaza el log-odds del hazard según el cambio de FICO desde la originación:
  $$
  \text{logit}\, h^{act}_t = \text{logit}\, h_t + \gamma \cdot \Delta FICO_i, \qquad \gamma = -0{,}01423
  $$
  $\gamma$ es la pendiente de la mora temprana (1 a 30 días) contra el cambio de FICO, controlando por la PD de originación.
- **Métodos alternativos** (sensibilidades):
  - (a) reemplazar el FICO en el scorecard;
  - (b) usar la pendiente del FICO de originación.

### 4.6 Forward-looking (notebook 07)

**Satélite.** Explica el desvío trimestral de la tasa de default a 12 meses respecto de la PD del modelo. Es un WLS pesado por préstamos, con errores HAC, sobre 2008-2018:

$$
\text{logit}(DR_q) - \text{logit}(\overline{PD}_q) = \alpha + \beta \cdot u^{12}_q + \theta \cdot \text{tendencia}_q
$$

$\beta = 0{,}141$ por punto de desempleo (error estándar 0,062).

**Escenarios.** Cada escenario $s$ multiplica las odds del hazard:

$$
f_{s,k} = \exp\left(\beta\,(u_{s,k} - u_{cal})\right)
$$

$u_{cal} = 3{,}96\,\%$ es el desempleo de la ventana de calibración PIT.

- **Variante de reemplazo.** Durante los 36 meses de los escenarios, la PD es el nivel PIT por el factor del escenario. Desde el mes 37 es el nivel largo.
- **Ponderación.** Base, adverso y severamente adverso pesan 60/30/10.

### 4.7 Motor de ECL (notebook 08, `src/ecl/motor.py`)

**Stages 1 y 2**

$$
ECL_i = \sum_s w_s \cdot LGD_i \sum_{t=1}^{T_i} PD^{marg}_{i,t,s} \cdot EAD_{i,t} \cdot (1 + r_i)^{-t}
$$

- En Stage 1, $T_i = \min(12, \text{remanente})$. En Stage 2, $T_i$ es el remanente.
- $PD^{marg}$ es la PD actualizada por FICO, la misma que decide el SICR.
- El descuento usa la tasa del contrato.
- No hay doble descuento: la LGD ya descuenta el recupero a la fecha de default.
- Ponderar las PD por escenario da la misma ECL que ponderar las ECL de cada escenario, porque la ECL es lineal en la PD.

**Stage 3**

$$
ECL_i = P(\text{charge off} \mid 31\text{-}120,\ m_i) \cdot \text{saldo}_i \cdot LGD_i
$$

- $m_i$ son los meses desde el último pago.
- La probabilidad sale de flujos por cohorte de último pago: las cohortes cerradas (mayo a octubre de 2018) dan el flujo de charge offs que termina teniendo cada cohorte.
- Los préstamos en *Default* y los que no registran ningún pago quedan con probabilidad 1.
- La **tasa de cura** es el complemento, $1 - P(\text{charge off})$.

## 5. Decisiones

Todas fueron tomadas por Nico. El motivo está en el notebook indicado.

| Fecha | Decisión | Motivo | Notebook |
|---|---|---|---|
| 20/12/2026 | Recalibrar la PD 12m a la tasa reciente (2017-04 a 2018-03) | La tasa de default sube desde 2013; el promedio largo subestima las cosechas recientes | 02 |
| 20/12/2026 | PIT pleno los primeros 12 meses y reversión lineal al nivel largo hasta el mes 36 | No extender las condiciones actuales a toda la vida del préstamo | 03 |
| 20/12/2026 | LGD con fractional logit | Respeta el rango [0, 1] y admite valores exactos en 0 y en 1, a diferencia de una regresión beta | 04 |
| 21/12/2026 | Llevar la LGD al nivel de las cosechas 2015-2016 | El mismo criterio PIT que la PD | 04 |
| 21/12/2026 | EAD con 4 cuotas impagas | Es la deuda sobre la que se midió la LGD y reproduce la EAD real de los defaults | 05 |
| 21/12/2026 | SICR con cociente 2x y piso absoluto de 0,5 pp | Evita que PD muy bajas pasen a Stage 2 por cambios irrelevantes | 06 |
| 22/12/2026 | Staging con el método (c), pendiente de mora temprana | Mide el cambio de riesgo del mismo deudor, como pide la norma | 06 |
| 22/12/2026 | Mora de 16 a 30 días completa a Stage 2; *Grace* sigue la regla general | Cerca del 78 % de los de 16-30 días termina en charge off | 06 |
| 22/12/2026 | Escenarios de la Fed de febrero de 2019, ponderados 60/30/10 | Escenarios públicos y contemporáneos a la fecha de reporte | 07 |
| 22/12/2026 | β central de 0,141, con rango de 0,09 a 0,22 como sensibilidad | El mínimo sale de sacar un año por vez (0,092, sin 2014) y el máximo, de estimar solo con 2012-2018 (0,218) | 07 |
| 22/12/2026 | Reemplazo por 36 meses y después el nivel largo | Es más simple y transparente que combinar el escenario con la reversión | 07 |
| 22/12/2026 | ECL de Stage 1 y 2 con la PD actualizada por FICO | Coherencia: la misma PD que decide el stage | 08 |
| 22/12/2026 | Stage 3 con la probabilidad de charge off estimada por flujos de mora | Una parte de los préstamos con 31-120 días se cura | 08 |
| 22/12/2026 | Descuento con la tasa contractual | No hay datos de la comisión de originación por préstamo | 08 |

## 6. Resultados a marzo de 2019

**Por stage, ponderado 60/30/10**

| Stage | Préstamos | Saldo (USD M) | ECL (USD M) | Cobertura |
|---|---|---|---|---|
| 1 | 796.728 | 8.510,5 | 462,1 | 5,43 % |
| 2 | 89.695 | 755,2 | 212,0 | 28,07 % |
| 3 | 21.481 | 244,6 | 196,2 | 80,20 % |
| **Total** | **907.904** | **9.510,4** | **870,3** | **9,15 %** |

**Por escenario**

| Escenario | ECL (USD M) | Cobertura |
|---|---|---|
| Base | 766,1 | 8,06 % |
| Adverso | 970,3 | 10,20 % |
| Severamente adverso | 1.195,4 | 12,57 % |
| Ponderado 60/30/10 | 870,3 | 9,15 % |

**Waterfall, en USD M**

| Paso | Aporte | Acumulado |
|---|---|---|
| Punto de partida | | 555,7 |
| PD PIT | +52,5 | 608,2 |
| LGD PIT | +10,3 | 618,5 |
| Forward-looking | +61,8 | 680,3 |
| EAD con 4 cuotas impagas | +70,0 | 750,3 |
| Stage 2 de por vida | +37,4 | 787,7 |
| PD actualizada por FICO | +111,4 | 899,1 |
| Cura en Stage 3 | −28,8 | 870,3 |

El punto de partida usa la PD de largo plazo, la LGD sin el ajuste PIT, la EAD del cronograma, todo a 12 meses y Stage 3 con PD 1.

**Otros resultados**

- **Stage 3.** La P(charge off | 31-120) media es 87,2 % (rango de 79,3 % a 92,1 %), así que la tasa de cura es 12,8 %.
- **Por grade.** La cobertura sube de 4,4 % en el grade A a 22,0 % en el G.
- **Referencia.** LendingClub, ya como banco y bajo CECL, provisionaba en 2021 el 6,4 % de sus préstamos de consumo. Este modelo da 7,3 % para Stage 1 y 2, pero no son comparables de forma directa: CECL es de por vida para toda la cartera y acá el Stage 1 es a 12 meses.

## 7. Validación (notebook 09)

El semáforo de cada componente es el peor de sus criterios. Ningún criterio da rojo, con una salvedad en la LGD: su mejora sobre una constante se mide después de recalibrarla al nivel del test. Antes de ese ajuste era de −0,2 % (RMSE de 0,0919 contra 0,0917, notebook 04), que con el mismo umbral sería rojo.

| Componente | Semáforo | Criterios principales |
|---|---|---|
| PD 12m | Amarillo | Gini OOT de 0,351, contra 0,394 del grade; caída de 10 % desde train; PSI de 0,005; calibración fuera de la ventana de 0,96, sin deciles que subestimen |
| PD lifetime | Amarillo | Backtesting de 1,10x a 36 meses y 1,16x a 60, conservador; PD 12m condicional de 6,01 % contra 6,11 % observado, un control de coherencia dentro de la muestra |
| LGD | Amarillo | Después de recalibrar, mejora el RMSE de una constante en solo 0,17 %; antes, −0,2 %. El nivel está calibrado sobre el mismo test |
| EAD | Verde | La deuda real de los defaults es 1,006 a 1,021 veces la EAD con 4 cuotas impagas |
| Staging | Amarillo | El Stage 2 crece de forma monótona con el grade; no hay matriz de migración |
| Forward-looking | Amarillo | t de β de 2,3; sacar un año lo mueve entre 0,092 y 0,168 |
| ECL | Amarillo | La mayor sensibilidad es −12,8 %, con la PD del segmento; la cobertura sube con el grade |

**Sensibilidades de la ECL** (notebook 08)

| Supuesto alternativo | Cambio de la ECL |
|---|---|
| PD del segmento de originación | −12,8 % |
| EAD con el cronograma puro | −11,0 % |
| Staging (a) | −7,2 % |
| Staging (b) | −6,5 % |
| Umbral de SICR 1,5x | +6,9 % |
| Umbral de SICR 3x | −4,9 % |
| β = 0,09 | −3,6 % |
| β = 0,22 | +6,7 % |
| Stage 3 sin cura | +3,3 % |
| LGD sin ajuste PIT | −1,7 % |
| Variante multiplicativa | −0,2 % |

## 8. Limitaciones y riesgos de modelo

El registro completo, con 15 riesgos, está en la sección 10 del notebook 09. Estos son los **materiales**:

1. **Sin historia mensual de pagos.** Obliga a estimar la fecha de default y deja sin matriz de migración ni backtesting del SICR.
2. **Un solo ciclo macro.** La cartera de 2012 en adelante no vio una recesión.
3. **Satélite frágil.** El signo esperado de β aparece solo si se incluye una tendencia lineal: con el desempleo solo es negativo (−0,137). Con la tendencia, el signo se mantiene al sacar un año por vez, pero el nivel cambia.
4. **Ventana PIT sin validación independiente.** La PD y la LGD se llevaron al nivel de la misma ventana con que se las evalúa. La PD 12m condicional tampoco es una prueba independiente, porque los hazards se ajustan con los mismos préstamos.
5. **PD actualizada calibrada con mora temprana**, porque no hay historia de FICO con default posterior.
6. **Lending Club como proxy de un banco.** Es un solo prestamista de EE.UU. con préstamos sin garantía.

Otras limitaciones:

- La EIR es igual a la tasa contractual, sin la comisión de originación.
- La EAD es solo de capital.
- Con la variante de reemplazo, la PD salta al nivel largo en el mes 37.
- El flujo de cura supone una cartera estable.
- La LGD casi no discrimina.

## 9. Uso y mantenimiento

**Reproducción.** Con `python -m ecl.pipeline` se corre todo, desde `data/interim/loans.parquet` hasta `ecl_prestamo.parquet`.

- Tarda unos 3 minutos.
- Escribe en `data/pipeline` y compara con `data/processed`.
- Reproduce la ECL de USD 870,3 M al centavo.

**Para usarlo en una entidad**

- Reemplazar los datos por la historia mensual propia y recalibrar todos los parámetros.
- Agregar la matriz de migración y el backtesting del SICR.
- Estimar el satélite con más de un ciclo y con las variables macro locales.
- Usar la EIR con comisiones.

**Frecuencia.** En producción se recalcula en cada cierre: el staging y la ECL mensualmente, la calibración PIT anualmente y el redesarrollo de los modelos cada 2 o 3 años, o antes si el PSI supera 0,25.

**Notebooks**

| Notebook | Contenido |
|---|---|
| `01_default_y_cohortes` | Definición de default, fecha estimada, cohortes |
| `02_pd_12m` | Scorecard WOE y recalibración PIT |
| `03_pd_lifetime` | Hazards de default y prepago, reversión |
| `04_lgd` | LGD realizada y fractional logit |
| `05_ead` | Perfil de EAD y cuotas impagas |
| `06_staging` | FICO actual, SICR y stages |
| `07_forward_looking` | Satélite y escenarios de la Fed |
| `08_motor_ecl` | ECL por préstamo, waterfall y sensibilidades |
| `09_validacion` | Semáforo por componente y registro de riesgos |
