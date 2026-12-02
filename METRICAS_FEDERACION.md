# Coste de red y procesamiento de los cuatro modos

En el cuarto fold de la receta C, el MLP mueve **165,98 MB** en local y
centralizado, **31,02 MB** en federación por estación y **172,76 MB** en
federación por gateways si se cuentan todos los enlaces. Los gateways reducen
el enlace del nodo central a **6,78 MB**; los **165,98 MB** restantes van de las
estaciones a los gateways.

## Reproducir

El [script](scripts/federation_costs.py) analiza ejecuciones guardadas, sin
volver a entrenar. Genera una fila por modo, modelo, adaptación, semilla y fold.
Desde la raíz del repositorio:

```bash
uv run ./scripts/federation_costs.py reports/backtests/backtest_YYYYMMDD_HHMMSS \
  --output reports/metricas_federacion.csv
```

Puedes pasar un directorio de backtest, un `fold_004` o varios directorios de
ejecución individual. `--fold 4` y `--model mlp` son filtros repetibles.
`--data-format hourly` sustituye los CSV por series horarias en los enlaces de
datos. Si moviste los datos, usa `--raw-root` para los CSV y `--prepared-root`
para la copia de `data/backtests` con su estructura original. Sin `--output`
el CSV se escribe en la salida estándar. Una celda vacía indica que la métrica
no se puede recuperar o no aplica.

Para reproducir el ejemplo mientras estén disponibles los artefactos locales:

```bash
uv run ./scripts/federation_costs.py \
  /tmp/opencode/fd-airquality-losses/reports/backtests/pm25-receta-c-es6-lr2-20261130T203346Z/backtest_20261130_203449 \
  --fold 4 --output reports/metricas_federacion_fold4.csv
```

## Modelo de red

| Modo | Envío de mediciones | Intercambio con el nodo central |
|---|---|---|
| Local | Estación → central | El central ajusta un modelo independiente por estación y calcula allí los pronósticos y las métricas. |
| Centralizado | Estación → central | El central ajusta un modelo común y calcula allí los pronósticos y las métricas. |
| Federado por estación | Las mediciones quedan en la estación. | El central distribuye el estado para cada ajuste o evaluación. Cada estación devuelve pesos cuando corresponde y reporta métricas. |
| Federado por gateway | Estación → gateway asignado | Los gateways reciben el estado, devuelven pesos y reportan métricas, incluidas las desglosadas por estación. |

Se cuenta una copia del histórico relevante por estación y fold. Dentro de un
fold se reutilizan las mediciones ya recibidas; no se reenvían por cada ventana
o época. Si se reutiliza el histórico entre folds o ejecuciones, su volumen no
se suma de nuevo. Los resultados se producen donde se ejecuta la evaluación;
el protocolo no contempla distribuir pronósticos a consumidores externos.

Las ejecuciones nuevas guardan `network_metrics.csv` con el número de mensajes,
el volumen de pesos serializados, métricas y control en cada sentido, y el
tiempo de envío y espera en Flower. Cuenta los registros de aplicación
efectivamente intercambiados, incluidos los de soporte, las evaluaciones de
ronda y las etapas de SecAgg+. En SecAgg+, parte de la actualización
enmascarada viaja dentro de registros de control y se contabiliza allí.

Para ejecuciones anteriores, el script reconstruye los pesos desde los
contadores y estados por ronda, las métricas desde los CSV de estación y
gateway, y el control desde el calendario y la configuración de los mensajes.
En esos casos los pesos se contabilizan como tensores sin cabeceras de
serialización y `traffic_basis` identifica la estimación. Si una ejecución
antigua de SecAgg+ solo guardó el total de registros de ajuste, se conserva
ese total sin volver a sumar sus métricas o control. Estos volúmenes no
incluyen cabeceras del transporte, retransmisiones ni compresión de red.

## Resultados de red: fold 4 de la receta C

**21 estaciones, 4 gateways, 5 rondas, semilla 42.** El panel suma
**165.979.089 bytes** de CSV de PM2.5 de cinco minutos hasta el fin exclusivo
del test (`2026-11-26 13:00 UTC`). MB equivale a un millón de bytes.

| MLP: datos, pesos y mensajes por tramo | Local | Centralizado | Por estación | Por gateway |
|---|---:|---:|---:|---:|
| Datos estación → central | 165,98 MB | 165,98 MB | 0 | 0 |
| Datos estación → gateway | 0 | 0 | 0 | 165,98 MB |
| Pesos hacia el central | 0 | 0 | 6,94 MB | 1,36 MB |
| Pesos desde el central para ajuste | 0 | 0 | 7,14 MB | 1,36 MB |
| Pesos desde el central para evaluación | 0 | 0 | 15,71 MB | 2,99 MB |
| Métricas hacia el central | 0 | 0 | 1,072 MB | 1,026 MB |
| Control desde el central | 0 | 0 | 0,153 MB | 0,043 MB |
| **Enlace central, ambos sentidos** | **165,98 MB** | **165,98 MB** | **31,02 MB** | **6,78 MB** |
| **Todos los enlaces** | **165,98 MB** | **165,98 MB** | **31,02 MB** | **172,76 MB** |
| Ahorro en todos los enlaces frente al centralizado | 0 % | 0 % | **81,3 %** | **−4,1 %** |

Cada copia del estado del MLP tiene **68.016 bytes** de tensores. El escenario
por estaciones tiene **441 peticiones y 441 respuestas**; el de gateways,
**84 y 84**, respectivamente. Los gateways reducen el tráfico del enlace
central **un 78,1 %** respecto al federado por estación, pero siguen enviando
métricas por estación: por eso baja mucho más el volumen de pesos que el de
métricas. Frente al centralizado con CSV, el ahorro en el enlace central es
**81,3 %** por estaciones y **95,9 %** por gateways.

| Modelo | Enlace central por estación | Enlace central por gateway | Todos los enlaces por gateway |
|---|---:|---:|---:|
| Autoencoder-tiny | 3,60 MB | 1,52 MB | 167,50 MB |
| MLP | 31,02 MB | 6,78 MB | 172,76 MB |
| FlowState-R1 + LoRA | 64,01 MB | 13,10 MB | 179,08 MB |
| TTM-R3 + LoRA | 131,29 MB | 26,01 MB | 191,99 MB |
| TTM-R3 + FLoRA | 4.827,12 MB | 239,82 MB | 405,80 MB |

FLoRA acumula adaptadores y aumenta el tamaño de las descargas sucesivas. Si los
enlaces de datos transportan **series horarias** en vez de CSV, la referencia
baja a **5,85 MB** (8 bytes de fecha y 4 de valor por posición, incluidos los
huecos). En ese escenario, el MLP por estación mueve **31,02 MB** y el de
gateways **12,63 MB** en toda la red: ninguno ahorra tráfico frente al envío
directo de la serie horaria.

## Resultados de procesamiento: mismo fold

| MLP | Local | Centralizado | Por estación | Por gateway |
|---|---:|---:|---:|---:|
| Ajuste en el nodo central | 13,94 s | 8,20 s | 0 s | 0 s |
| Ajuste en clientes, suma de tiempos | 0 s | 0 s | 19,77 s | 17,17 s |
| Ajuste en clientes, paralelo ideal por ronda | — | — | 2,56 s | 7,88 s |
| Pasos del optimizador, todos los nodos | 2.956 | 1.932 | 3.226 | 2.758 |
| Ventanas procesadas durante el ajuste, con repeticiones | 189.184 | 123.648 | 191.795 | 170.385 |
| Ventanas de test en el nodo central | 3.380 | 3.380 | 0 | 0 |
| Ventanas de test en clientes | 0 | 0 | 3.380 | 3.380 |
| Operaciones escalares del promedio de pesos en el centro | — | — | 3.383.796 | 595.140 |
| Tiempo de pared registrado en la simulación | 20,10 s | 13,78 s | 85,61 s | 46,29 s |

Los dos federados desplazan fuera del nodo central los pasos del optimizador y
las predicciones sobre las mediciones. En el MLP son **56.675.840
multiplicaciones-acumulaciones** de las capas densas en test. Los gateways
reducen un **82,4 %** la aritmética de FedAvg frente a federar por estación.
El modelo de promedio cuenta `P × (2 × K − 1)` por ronda con `P` parámetros y
`K` clientes que aportaron pesos, sin incluir auditoría ni métricas.

| TTM-R3 | Ajuste centralizado | Ajuste sumado en estaciones | Ajuste sumado en gateways | Agregación central por estación / gateway |
|---|---:|---:|---:|---:|
| LoRA | 79,45 s | 271,20 s | 161,75 s | 0,47 s / 0,15 s |
| LoRA-FAIR | — | 276,67 s | 172,81 s | 399,84 s / 368,83 s |

La suma de tiempos de clientes mide trabajo acumulado. El paralelo ideal suma
el tiempo del cliente más lento de cada ronda y deja fuera la espera, la
agregación y los límites de concurrencia. El tiempo de pared de la simulación
incluye coordinación y esperas; no predice la latencia de la red desplegada.
Los presupuestos de ajuste y el número de ventanas procesadas difieren entre
modos, así que los tiempos describen estas ejecuciones.

En ejecuciones nuevas se guardan también los tiempos de evaluación (pronóstico,
calibración cuando corresponde y cálculo de métricas), y los de agregación
central de pesos y métricas. La validación interna por época ya está incluida en
el tiempo de ajuste. Los artefactos de este ejemplo no separan el tiempo de
inferencia. El coste del preprocesamiento de los CSV y el de su transmisión
física no forman parte de los tiempos de simulación.
