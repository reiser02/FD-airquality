# FD-airquality

Simulación de predicción de PM2.5 (`PM25`) con Flower (`flwr`): clientes por
estación o por gateway geográfico y un servidor que agrega pesos.
Es independiente: contiene su propio tratamiento de datos y lee una copia local
de los CSV, sin importar código ni configuración de otro proyecto.

**Protocolo actual:** ventanas con ausencias conservadas, tratamiento del contexto
por modelo, targets enmascarados, MASE/RMSSE y CRPS aproximado desde cuantiles.
MLP/NLinear/NHITS usan el paquete **NeuralForecast 3.1.4**, no copias locales.
La evaluación temporal se ejecuta con `backtest`, incluso para un solo corte.
Permite reservar un holdout de forma explícita y, en federado, libera datos
**periódicamente dentro de cada fold**. Consulta [la guía de evaluación temporal](TEMPORAL_EVALUATION.md)
para comandos, garantías, comparación estricta, cuantiles y limitaciones.

**Cada fold reinicia el modelo y su normalización fija.** El histórico de datos
puede ser expansivo o deslizante, pero nunca se heredan pesos ni adaptadores
entrenados en otro fold. La evaluación final también se ajusta desde su estado
inicial; solo se mantiene aprendizaje entre rondas dentro del fold federado.

## Ejecutar

Requiere Python 3.11, `uv`, los datos de cinco minutos bajo
`data/raw/datos_estaciones_5m/` y la [referencia horaria de Mompeán](#datos-brutos-y-control-de-calidad-externo).

```bash
uv sync --locked
uv run fd-airquality prepare-backtest
uv run fd-airquality backtest
uv run fd-airquality models
uv run pytest
uv run ruff check src tests
```

La configuración raíz prepara cuatro folds, usa todas las estaciones elegibles y
ejecuta el backtest con una sola semilla (`42`). Para una prueba acotada usa
`--config tests/integration/smoke.toml`;
indica explícitamente el manifest que imprime `prepare-backtest`. El backtest
no se ejecuta al instalar.

Ejecuta los comandos desde la raíz de este repositorio. La CLI carga automáticamente
[`fd-airquality.toml`](fd-airquality.toml): PM2.5, contexto común de **90 horas**, horizonte
de 12 y ventanas cada **4 horas** en entrenamiento y evaluación. `prepare-backtest` calcula el calendario a
partir de los CSV, incluso con un solo fold. Los extremos derechos son exclusivos.
Los CSV municipales de `airquality.data.fetch` guardan marcas UTC sin zona.

`PM25` es el único contaminante del modelado; también se acepta `pm25` en CLI y TOML.
La descarga municipal incluye PM2.5 y PM10; el segundo sirve para contrastar
incidencias entre canales. La preparación conserva intactos los CSV brutos.
Los manifests históricos de otros contaminantes no se usan para nuevas ejecuciones:
vuelve a ejecutar `prepare-backtest` para generar los de PM25.

Para depurar una ejecución individual, ejecuta `prepare-backtest --folds 1`.
`simulate` usa la preparación de PM25 de un fold más reciente, calcula cuántas
particiones hay y lanza **`uv run --frozen flwr run`**, con el simulador oficial
Ray y la API de mensajes de Flower 1.40. Con el TOML raíz ejecuta cinco rondas
con hasta 50 épocas locales por ronda. Ejecuta un cliente simultáneo por GPU
utilizable, hasta el número de clientes; en CPU, uno cada vez. No emplea la API
obsoleta `start_simulation`. FedAvg, FedProx y el protocolo SecAgg+ son de Flower.
FLoRA y LoRA-FAIR usan su propia agregación de factores.

Con `--device cuda` se comprueba una operación real y su sincronización, no solo
`torch.cuda.is_available()`. Si CUDA no está disponible o no puede ejecutar los
kernels, se avisa y se continúa en CPU; el dispositivo efectivo queda en `run.json`.
El launcher configura automáticamente Ray: una GPU completa por cliente y tantos
clientes simultáneos como GPUs utilizables (sin superar el número de clientes).
En CPU/fallback no se reservan GPUs y el entrenamiento de clientes es secuencial.
No hay que configurar `workers` ni `client-gpus`; esas opciones ya no se admiten.

### Configuración por archivo

Usa [`fd-airquality.toml`](fd-airquality.toml) como referencia: sus comentarios
explican las opciones activas e incluyen ejemplos para las opcionales.
Para una misma clave, la prioridad es:

**argumento explícito en CLI > sección del comando > `[run]` > valor interno**.

- `[prepare-backtest]`: fuentes, filtrado, geometría, folds, panel e historial.
- `[run]`: opciones compartidas por `simulate`, `baseline` y `backtest`.
- `[gateways]`: número de clientes y semilla del agrupamiento geográfico para
  `simulate`, `backtest` y `plot-gateways`.
- `[simulate]`, `[baseline]`, `[backtest]`: opciones específicas y valores que
  sobrescriben `[run]`. Conviene fijar `manifest` y `output-dir` en estas tablas:
  `backtest` usa `backtest_manifest.json`; `simulate` y `baseline` admiten el de
  una preparación de un fold o el `manifest.json` del fold elegido. Si preparaste
  datos en una ruta personalizada, indícalo: la búsqueda automática mira `data/backtests/`.
- `[missing]`: políticas de contexto por modelo cuando `missing-policy = "auto"`.
- `[availability]`: umbrales por modelo que prevalecen sobre el umbral general
  (`training-data-availability-threshold`), sin cambiar la evaluación.
- `[inspect]` admite `manifest`; `[compare]` admite `runs`, `output` y
  `allow-training-differences`. `[plot]` admite `output`, pero la fuente se pasa
  como argumento posicional en la CLI.

Las claves coinciden con los argumentos, sin `--`. Usa arrays TOML no vacíos para
listas. `print-command` y
`allow-training-differences` usan booleanos TOML (`true`/`false`); opciones como
`early-stopping` y `probabilistic` usan enteros `0`/`1`. Por ejemplo:

```toml
[run]
selection-metric = "macro-mase"
num-server-rounds = 10

[backtest]
models = ["mlp", "autoencoder", "nlinear", "nhits"]
modes = ["local", "centralized", "federated"]
```

```bash
# Usa el archivo predeterminado; este argumento prevalece sobre sus valores:
uv run fd-airquality backtest --num-server-rounds 2
# Usa solo este otro archivo, sin heredar fd-airquality.toml:
uv run fd-airquality prepare-backtest --config tests/integration/smoke.toml
uv run fd-airquality backtest --config tests/integration/smoke.toml \
  --manifest data/smoke_backtests/<preparacion>/backtest_manifest.json
```

`--config` funciona antes o después del subcomando. Las rutas relativas se resuelven
desde el directorio de ejecución, igual que las de CLI, no desde el archivo TOML.
Si no existe el archivo predeterminado, se usan los valores internos; un archivo
explícito inexistente, una clave desconocida o un tipo inválido producen un error.
Los argumentos de listas sustituyen la lista del archivo, también `--station`.
`--no-print-command` permite desactivar un `print-command = true` del archivo.

Si tienes un TOML antiguo con `[benchmark]`, traslada sus opciones a `[backtest]`
y elimina la sección antigua. Las opciones de preprocesamiento de `[prepare]`
pasan a `[prepare-backtest]`; elimina los cortes fijos. Para un único corte global,
fija `folds = 1` en `[prepare-backtest]` o usa `prepare-backtest --folds 1`.

Tras reservar el histórico inicial, el calendario observado se divide en bloques
casi iguales. Cada bloque termina con validación y test; su parte anterior se
añade al entrenamiento. `validation-hours` y `test-hours` en `[prepare-backtest]`
limitan esas duraciones a **672 horas (28 días) cada una** por defecto, también
con un solo fold. Se ajustan a las ventanas disponibles si no caben; la CLI
muestra la duración efectiva. Por ejemplo, para validar 14 días y probar 28:

```bash
uv run fd-airquality prepare-backtest --validation-hours 336 --test-hours 672
```

Con histórico expansivo, el siguiente fold puede entrenar con el test anterior
y las horas observadas posteriores a él, sin mirar su propio test. El último
test llega hasta la última hora observada en los datos seleccionados.

Si cambian los CSV, vuelve a ejecutar `prepare-backtest`: no hay que editar fechas.
Retira las opciones antiguas `step-hours`, `fold-gap-hours` o cortes fijos de
`[prepare-backtest]`. Usa el nuevo `backtest_manifest.json` para evaluar.

Al usar todas las estaciones, `min-stations = 15` en `[prepare-backtest]` exige
al menos 15 estaciones en común entre los folds. Puedes cambiarlo en el TOML
o con `prepare-backtest --min-stations N`. Para una prueba con una selección
explícita (`--station` o `station = [...]`), basta con una estación común.
En ambos casos siguen aplicándose los mínimos por estación y fold
`min-train-windows`, `min-validation-windows` y `min-test-windows`.

Para comparar estrategias, usa **la misma preparación de folds**:

```bash
uv run fd-airquality backtest --manifest data/backtests/<preparacion>/backtest_manifest.json \
  --models mlp --modes federated --strategies fedavg fedprox 'secagg+' --proximal-mu 0.01 --num-server-rounds 10
```

**FedAvg frente a SecAgg+** permite medir el efecto de enmascarar los pesos
manteniendo el entrenamiento local y el criterio de ponderación. SecAgg+
cuantiza antes de agregar, por lo que los resultados pueden diferir ligeramente.
Compara MASE y RMSSE en `temporal_comparison.csv` y el tiempo total en MLflow
(`runtime/wall-seconds`). Para SecAgg+, `round_metrics.csv` también muestra el
tiempo de la ronda de entrenamiento (`secagg-round-seconds`) y los bytes de
contenido de sus cuatro fases (`secagg-uplink-bytes`, `secagg-downlink-bytes`),
sin contar el transporte.

Para una corrida individual usa `simulate --strategy 'secagg+'`. Está disponible
por estación y por gateway, con al menos dos clientes activos por ronda agregada.
Con llegadas temporales, se aplaza la ronda si solo puede entrenar un cliente.
Se admiten modelos clásicos entrenables, LoRA y FFA-LoRA; FLoRA y LoRA-FAIR
requieren acceso a los factores individuales. SecAgg+ enmascara los pesos;
los recuentos y las métricas por cliente siguen visibles para la auditoría.

### Federación por gateways geográficos

`federated-gateways` usa un cliente de Flower por gateway. **K-medoids** agrupa
las estaciones por distancia Haversine sobre el
[catálogo municipal de PM2.5](src/fd_airquality/station_locations.csv), reconciliado
con `Datos_nuevos/station_coords.txt` del TFG de Mario Sáez (UPCT). El medoid
define el emplazamiento virtual. La semilla de la topología es independiente
de las semillas de los modelos. `num-clients` admite entre 1 y 25.

```toml
[gateways]
num-clients = 4
seed = 42

[backtest]
modes = ["local", "centralized", "federated", "federated-gateways"]
```

Selecciona cualquier subconjunto con `--modes`, o ejecuta solo este modo:

```bash
uv run fd-airquality backtest --modes federated-gateways
uv run fd-airquality simulate --mode federated-gateways --manifest <manifest-del-fold>
```

El backtest guarda `gateway_topology.json` una vez para todos los folds y
semillas de entrenamiento. Cada fold usa las estaciones elegibles de cada
gateway, incluso si el medoid queda fuera del panel. Flower mantiene el
número configurado de clientes; los gateways inactivos no agregan pesos.
Las ventanas y los escaladores se construyen por estación. El gateway reúne
esas ventanas para entrenar, aplicando la cuota por estación y época. El
servidor recibe actualizaciones de gateways y evalúa MASE/RMSSE macro por
estación sobre el panel habitual. `gateway_metrics.csv` muestra actividad,
soporte y tamaño de los tensores por gateway; `station_metrics.csv` añade la
asignación de cada estación.

El mapa superpone las estaciones y sus gateways sobre un recorte de
[OpenStreetMap](https://www.openstreetmap.org/#map=16/37.6057/-0.984). El
fondo local `src/fd_airquality/cartagena_osm.png` se dibujó con datos de
OpenStreetMap del 26-11-2026 por medio de Overpass (ODbL; véase
[openstreetmap.org/copyright](https://www.openstreetmap.org/copyright)).
Puede generarse sin conexión, sin preparar datos y sin entrenar. Lee
`[gateways]` por defecto o usa la asignación exacta de una ejecución anterior:

```bash
uv run fd-airquality plot-gateways --output reports/mapa-gateways.png
uv run fd-airquality plot-gateways \
  --topology reports/backtests/<backtest>/gateway_topology.json \
  --output reports/mapa-guardado.png
```

### Prueba pequeña con datos reales

```bash
uv run fd-airquality prepare-backtest --folds 1 --max-train-windows 128 \
  --station 'AQN1 - Puerto' --station 'AQN3 - Paseo Alfonso XIII'
uv run fd-airquality simulate --num-server-rounds 2
```

`max-train-windows` limita las ventanas distintas **por estación y época**, no el
batch de cada actualización. Cada época vuelve a sortear del conjunto admisible
completo; en federado, del bloque nuevo y de los bloques pendientes. Omite el límite para recorrer
todas las ventanas en cada época. La preparación registra la cuota en el manifest,
pero conserva el conjunto completo. Vuelve a ejecutar `prepare-backtest`
para aplicar el cambio a datos ya preparados. También admite
`--raw-root`, `--context`, `--horizon`, `--train-stride` y mínimos
`--min-train-windows`, `--min-validation-windows`, `--min-test-windows`
(valores internos 1/7/15; el TOML raíz exige 16/7/15).
`--error-scale-hours 672` fija la referencia de MASE/RMSSE a cuatro semanas;
no recorta el entrenamiento ni cambia el contexto de entrada.
`--zero-run-hours 24` controla el congelado de ceros: rachas cortas se conservan;
al acumular 24 horas observadas a cero se marca el fallo. Los huecos pausan el
contador, no lo reinician ni cuentan como ceros. Solo una hora válida no nula lo reinicia.
No se exige una racha para todo el test: cada ventana de evaluación abarca
90 + 12 horas de calendario y, con `masked`, puede contener valores ausentes.
En entrenamiento, `[prepare-backtest].window-padding = "none" | "right" | "both"` permite
desactivar el padding, añadirlo a la derecha o a ambos extremos. El TOML principal
activa `both`; para desactivarlo, usa `window-padding = "none"` y prepara de nuevo.
No cambia las etiquetas ni las ventanas de evaluación.
Consulta `uv run fd-airquality prepare-backtest --help` y `uv run fd-airquality simulate --help`.

### Datos brutos y control de calidad externo

La red municipal se actualiza con el [`fetch` de `reiser02/airquality`](https://github.com/reiser02/airquality/blob/bc594580197ab63e6edf531e91e582ea7c0656da/src/airquality/data/fetch.py):

```bash
# Ejecutar desde una copia de reiser02/airquality. Descargar a una carpeta de verificación.
TZ=UTC uv run python -m airquality.data.fetch --query 5min --pollutants PM25 PM10 \
  --start-date 2022-12-31T23:00:00+00:00 --output-dir /ruta/descarga-cartagena
```

Al actualizar `data/raw/datos_estaciones_5m/`, recorta cada CSV nuevo al inicio
del anterior y sustituye solo si, hasta el final anterior, coinciden exactamente
las marcas, las ausencias y los valores. Conserva los ficheros que el servidor
no extienda o devuelva con un histórico diferente.

La referencia se descarga desde el portal oficial de la CARM:

```bash
uv run python -m fd_airquality.fetch_mompean --desde 2024-01-01 --hasta AAAA-MM-DD
```

**`TFG_NO_PUBLICADO` — Mario Sáez (UPCT). Pendiente de sustituir por la cita
publicada.** Del TFG proceden las ideas del descarte de mayo–junio, Pearson y
el cociente de niveles. La preparación muestra el recordatorio en consola y en
`prepare.log`.

Con el TOML raíz, las reglas se aplican a la red municipal antes de crear ventanas:

- **Incidente conocido:** se anulan las horas que empiezan en
  `[2026-05-08 22:00, 2026-06-12 01:00)` UTC. La exclusión fija es retrospectiva.
- **Mompeán:** se convierte la hora civil publicada de fin de intervalo a UTC y se
  resta una hora. Se omiten las marcas ambiguas o inexistentes del cambio de hora.
  Para cada hora se usan los últimos 28 días hasta esa hora, con al menos 168
  pares observados y excluyendo el incidente. Se anula la hora si Pearson es
  menor que `0,30` (o la estación es constante y Mompeán varía), o si el cociente
  de medianas sobre los mismos pares es menor que `0,075`, adaptación del
  `0,15` del TFG al nivel típico de la red low-cost frente a Mompeán (`0,5`).
  La regla supone que la hora de referencia completada está disponible al
  emitir el siguiente pronóstico; el portal no aporta tiempos de publicación.

Las exclusiones son `NaN` en contexto y objetivos. Mompeán no entra al modelo ni
rellena huecos. `quality_exclusions.csv` da intervalos y motivos; `stations.csv`
da recuentos. Los bits de `quality_flags` en el NPZ son `64` para el incidente,
`128` para Pearson y `256` para nivel. Para desactivar una regla en una
comparación, usa `--no-exclude-may-june-2026` o `--mompean-csv ""`.

## Comparar modelos con y sin federación

Modelos disponibles con `--model`:

| Nombre | Implementación y entrenamiento |
| --- | --- |
| `mlp` | MLP del paquete NeuralForecast |
| `autoencoder` | Encoder con cuello de botella, decoder de reconstrucción y cabeza de forecasting |
| `autoencoder-tiny` | Variante para inferencia embebida: cuello fijo de 4 unidades, dos capas densas en inferencia |
| `nlinear` | NLinear del paquete NeuralForecast |
| `nlinear-point` | NLinear con salida puntual y MSE, aunque se evalúe con cuantiles calibrados |
| `nhits` | NHITS del paquete NeuralForecast, con su tratamiento de máscara en los residuos |
| `linear-6lags` | Regresión directa de 6 retardos (1, 2, 3, 24, 48 y 72 h); 84 parámetros para 12 salidas |
| `seasonal-naive` | Referencia local sin entrenamiento: misma hora a 24, 48 o 72 h, o última lectura válida |
| `holt` | Nivel y tendencia aditivos; coeficientes por estación elegidos en validación |
| `ttm-r3` | Granite TTM-R3, checkpoint `90-30-dec-90-r3`, adaptación interna |
| `patchtst-fm-r2` | Granite PatchTST-FM-R2, fuera de las matrices predeterminadas; solo por selección explícita |
| `flowstate-r1` | Granite FlowState-R1/1.0, adaptación interna experimental |

Los tres Granite cargan **pesos preentrenados reales**, con revisiones SHA fijadas;
no se reemplazan por arquitecturas aleatorias. Se sustituyó el MLP externo por
**LoRA dentro de las lineales**. Los pesos base no reciben gradientes, pero
autograd atraviesa las capas adaptadas. Zero-shot no instala adaptadores ni entrena.
FlowState no publica soporte oficial de fine-tuning: su adaptación es una
integración experimental del proyecto, no una función oficial IBM.

TTM fija la revisión `417bfc83545095031c2a002ddfe73ac6b700ea1a`: contexto y contexto
residual **90**, salida nativa 30. Se usan las primeras 12 salidas, también para la
pérdida. Todos los modelos comparten el mismo manifest; no se inventa historia.
No compares directamente con las preparaciones históricas de 72/512.

```bash
uv run fd-airquality prepare-backtest --context 90
# Ejecuta la matriz completa por fold en la preparación más reciente:
uv run fd-airquality backtest --num-server-rounds 5
```

En cada fold, `backtest` evalúa cada modelo Granite en **zero-shot dentro de los
cuatro modos**. Los dos modos federados añaden LoRA, FFA-LoRA, FLoRA y LoRA-FAIR;
local y centralizado añaden LoRA y FFA-LoRA. Con TTM-R3 y FlowState-R1 por defecto
son **32 configuraciones de Granite**, **28 controles entrenables** y **2
referencias locales** (SeasonalNaive y Holt): **62 ejecuciones por fold**.
Zero-shot se ejecuta una vez por modelo, modo y fold, aunque se indiquen varias
semillas, rangos o estrategias; los clásicos no se duplican por rango.
Por defecto el backtest evalúa
todos los folds y publica su media, sin seleccionar una configuración.
El flujo de desarrollo/holdout requiere
`--stage development` explícito. FLoRA y LoRA-FAIR no tienen modalidades
centralizadas nativas ni se cruzan automáticamente con FedProx.

### Inferencia en sistemas embebidos

Con contexto de 90 horas y horizonte de 12, `autoencoder-tiny` entrena **874
parámetros**. En inferencia solo usa `Dense(90, 4) → ReLU → Dense(4, 12)`, con una
conexión residual desde el último valor del contexto preprocesado. El decoder que
reconstruye el contexto se usa solo al entrenar. El predictor usa **424 parámetros**
(1.696 bytes en FP32) y **408 multiplicaciones-acumulaciones** en las capas densas
por pronóstico. Son cifras del núcleo, no del checkpoint completo ni de la RAM
o la latencia del dispositivo. El predictor es puntual; la evaluación puede
añadir incertidumbre sin cambiarlo.

Para un microcontrolador, no hace falta portar PyTorch, NeuralForecast ni Flower:
se pueden implementar las dos capas en C con los tensores `encoder.0.*` y
`forecast.*` del checkpoint. Hay que reproducir el preprocesado y la inversión
de escala configurados: por defecto se normaliza solo el contexto observado, se
rellenan huecos con `ffill` y se resta el último valor antes del encoder y se
suma de nuevo a la salida. La implementación de inferencia debe validarse en el
dispositivo; no se incluye un binario ni se han medido su latencia o memoria.

Otros candidatos ligeros integrados:

- **SeasonalNaive** no entrena ni participa en Flower; usa un ciclo de 24 h por defecto.
- **Regresión de seis retardos** es el primer candidato entrenable que probaría
  en un dispositivo muy limitado. Se compara en local, centralizado y federado.
  Los 84 parámetros no incluyen el preprocesado; con `normalization = "window"`
  la normalización observa todo el contexto disponible.
- **`nlinear-point`** usa todas las horas de contexto (1.092 parámetros con la
  geometría principal). También admite los tres modos de entrenamiento.
- **Holt (nivel y tendencia)** conserva solo dos valores de estado mientras
  procesa el contexto horario. No comprime el calendario si faltan lecturas.
  Se compara una sola vez por fold, en local.

Además de MASE/RMSSE en el mismo panel, conviene medir latencia con batch 1,
pico de RAM y bytes de flash en el hardware objetivo.

### Modos secuenciales y candidatos paralelos por GPU

En cada fold, la matriz respeta el orden de `--modes` / `[backtest].modes`; por defecto:
**local → centralizado → federado por estación → federado por gateways**. Todos los casos de un modo deben
terminar antes de comenzar el siguiente.

- **Local y centralizado:** con `--device cuda`, se comprueba cada GPU
  visible y se ejecuta como máximo un candidato completo por GPU utilizable, en
  procesos independientes. Un candidato incluye modelo, adaptación, semilla y rango;
  no se reparten las estaciones de un mismo candidato local entre GPUs.
- **Federado por estación o por gateway:** un candidato cada vez. Flower/Ray reparte sus clientes entre las
  GPUs utilizables, una GPU completa por cliente: dos GPUs permiten dos clientes
  simultáneos, cuatro GPUs permiten cuatro, hasta el número de clientes.
  No se lanzan federaciones de modelos distintos simultáneamente.
- **CPU o CUDA no utilizable:** los candidatos se ejecutan secuencialmente; el
  fallback y el dispositivo efectivo quedan registrados.

`--max-parallel-models` limita los candidatos no federados simultáneos; si se omite,
el límite es el número de GPUs utilizables. Los clientes federados se dimensionan
automáticamente con una GPU por cliente, sin opciones de concurrencia manuales.
El límite de candidatos **no limita** los clientes de una federación.

```bash
# Dos candidatos como máximo en los modos no federados; en federado, Ray gestiona clientes:
uv run fd-airquality backtest --device cuda --max-parallel-models 2
```

Para limitar las GPUs visibles se puede usar `CUDA_VISIBLE_DEVICES` antes de iniciar
el comando; cada candidato no federado recibe una única GPU de ese conjunto y Ray
reserva una GPU por cliente federado. Las GPUs se comprueban individualmente y se
excluyen las no utilizables. Esto no reconfigura un SuperLink que ya estuviese
arrancado: debe iniciarse con el mismo conjunto de GPUs visibles.
Cada candidato debe caber por sí mismo en memoria. No se reducen automáticamente
batch, contexto, estaciones ni precisión ante un OOM: el error detiene la matriz.
Más concurrencia puede aumentar el uso de RAM/VRAM y no garantiza menor duración.

La primera ejecución con Granite descarga los pesos. LoRA necesita
backpropagation dentro del backbone; el backtest completo en CPU puede ser
costoso y no se lanza al instalar. Si eliges PatchTST explícitamente, ten en
cuenta que tiene unos 385 millones de parámetros (1,54 GB de pesos).

PatchTST usa autocast BF16 en CUDA solo si la GPU tiene soporte **nativo**; en GPUs
como la RTX 2080 Ti se ejecuta en FP32, también durante el entrenamiento de LoRA.
La emulación de tensores BF16 no basta para sus convoluciones cuDNN. No se desactiva
cuDNN ni se cambia la precisión de los otros modelos.

Para el checkpoint fijado de PatchTST se vectoriza la reconstrucción de parches
en FP32 cuando el ancho es el doble del stride. Conserva el orden de suma y el
gradiente sin recorrer los parches en Python. Las revisiones alternativas, la
ruta BF16 y otras geometrías mantienen la operación del paquete.

En CUDA, PatchTST divide entrenamiento y evaluación en microbatches de hasta 8
ventanas. El DataLoader de entrenamiento conserva los batches originales: se
acumulan gradientes ponderados por el número de targets, con un único clipping y
paso de AdamW por batch efectivo. La configuración principal usa un máximo de
64 ventanas por batch en todos los modos y conserva el último lote corto sin
repetir ventanas. FedProx se aplica una vez por batch efectivo. No se modifica
el batch del TOML, el checkpoint ni la arquitectura; puede haber pequeñas
diferencias por el orden de suma o por dropout.
Los logs y las métricas registran batch efectivo, microbatch y pasos del optimizador.
En modo local CUDA solo el modelo de la estación activa permanece en GPU; los
demás conservan sus estados independientes en CPU, también durante evaluación.
En federado, al acabar cada tarea de entrenamiento o evaluación, el actor de
Flower descarga el modelo a CPU, recoge los ciclos de referencias (como el de
PatchTST) y vacía la caché CUDA. Así no se acumulan modelos en VRAM entre rondas.
El evento `stage=cuda-cleanup` registra los MiB asignados y reservados tras la limpieza.

Puedes limitar la matriz, sin cambiar el soporte temporal:

```bash
uv run fd-airquality backtest --manifest data/backtests/<preparacion>/backtest_manifest.json \
  --models mlp autoencoder autoencoder-tiny nlinear nhits --modes local centralized federated
```

O ejecutar un caso individual:

```bash
uv run fd-airquality prepare-backtest --folds 1
uv run fd-airquality simulate --model autoencoder
uv run fd-airquality baseline --model autoencoder --mode local
uv run fd-airquality baseline --model autoencoder --mode centralized
uv run fd-airquality baseline --model ttm-r3 --mode local --adaptation zero-shot
uv run fd-airquality simulate --model ttm-r3 --mode federated-gateways --adaptation zero-shot
uv run fd-airquality simulate --model ttm-r3 --adaptation flora
uv run fd-airquality simulate --model patchtst-fm-r2 --adaptation lora-fair
uv run fd-airquality compare reports/<ejecucion1> reports/<ejecucion2>
```

- **Local:** un modelo independiente por estación, sin intercambio ni agregación;
  cada estación elige su checkpoint por su propia validación.
- **Centralizado:** un modelo entrenado con las ventanas de todas las estaciones;
  es un control **sin privacidad federada**. Conserva el escalado configurado y
  no concatena series raw a través de huecos o estaciones.
- **Federado:** modelo compartido; LoRA promedia factores, FFA agrega B, FLoRA
  apila actualizaciones y LoRA-FAIR refina la agregación.
- **Federado por gateways:** las estaciones agrupadas por proximidad forman los
  clientes de Flower.

`--adaptations zero-shot` evalúa los checkpoints Granite sin adaptar sus pesos,
una vez por cada modo elegido. En federado, Flower distribuye la evaluación entre
los clientes correspondientes y no inicia rondas de entrenamiento.
Para un backtest solo de referencias zero-shot, usa
`backtest --models ttm-r3 flowstate-r1 --adaptations zero-shot`.

Por fold, el modo local ajusta una sola vez cada modelo y el centralizado ajusta
una sola vez el modelo común. Ambos tienen acceso a todo su `train` autorizado
desde el inicio y conservan AdamW durante hasta `local-epochs` épocas, con
parada temprana. En los informes, `round=1` identifica el ajuste y `round=0`
una referencia sin ajuste.

En federado, la primera ronda intenta ajustar con el histórico inicial (hasta
**40 épocas**). Las siguientes parten del último modelo global aceptado y
ajustan con el bloque nuevo (**10 días**, hasta **20 épocas**) y los bloques
pendientes de rondas omitidas o rechazadas. Las lecturas antiguas pueden servir
de contexto. AdamW se
reinicia cada ronda; `num-server-rounds` fija las rondas federadas, no repite
los ajustes local ni centralizado. El siguiente fold reinicia el modelo.

En el backtest se sortean hasta **256 ventanas distintas por estación y época**.
Cada modo evalúa el test una vez por fold después de seleccionar exclusivamente
con validación; los presupuestos de entrenamiento no son equivalentes.

La configuración principal añade early stopping con paciencia y
`ReduceLROnPlateau` en las épocas locales, con MSE observado en unidades cuadradas.
En federado con llegadas, el tramo final de la ronda se reserva para validar.
Si ningún cliente puede entrenar y validar, se omite el ajuste y se conservan
los datos pendientes. Tras aceptar el primer candidato entrenado, se exige que
los siguientes mejoren al vigente en las mismas ventanas de validación.
Consulta [muestreo, padding, folds y controles de
entrenamiento](TRAINING_CONTROLS.md) para las reglas y opciones.

Se selecciona por **MASE macro de validación**. MASE/RMSSE usan diferencias a
24 horas. El TOML raíz usa los **28 días inmediatamente anteriores a cada split**
(`error-scale-reference = "pre-evaluation"`): validación usa el final del
entrenamiento y test usa las observaciones disponibles justo antes de su inicio.
Con `training` se usa el final del entrenamiento para ambos splits.
Los manifests existentes conservan su política; para aplicar la configuración
nueva hay que ejecutar `prepare-backtest` de nuevo.
El denominador es fijo por estación durante cada periodo y común a todos los modelos.
Solo se exigen los dos extremos observados; un hueco intermedio no invalida el par.
Se conservan las horas ausentes, sin compactar ni ampliar la referencia para compensarlas.
`inspect` muestra los pares disponibles; con `unfloored`, una escala nula o con
pares insuficientes queda indefinida. El TOML raíz exige al menos 24 pares;
`epsilon` aplica suelos ε y ε² sin inventar pares.
Antes de entrenar, `simulate`, `baseline` y `backtest` descartan las estaciones
cuya **métrica de selección de validación** no esté definida. La regla es común a
los cuatro modos y sus adaptaciones: no se deja una estación en unos candidatos
y fuera de otros. En `backtest` se fija un panel común a los folds de evaluación
y se audita en `temporal_exclusions.csv`. Para una ejecución individual, los
descartes aparecen en el log y en `excluded_stations.csv`. Se distingue
entre ausencia de pares, cobertura insuficiente y escala cero con pares disponibles.
Si todas quedan descartadas, se guarda el informe y se aborta antes de entrenar.
La preparación original y sus NPZ no se alteran; el panel efectivo queda en los
manifests de cada fold o en `runtime_manifest.json` para ejecuciones individuales.
La alternativa explícita es `--selection-metric macro-rmsse`. No hay cambio
automático de métrica ni ampliación de referencia. Los fallos de integridad o de
entrenamiento siguen abortando, sin cambiar el panel a mitad del experimento.
La normalización de entrada sigue ajustándose únicamente con entrenamiento.
Las evaluaciones nuevas calculan MASE/RMSSE y también MAE/RMSE en µg/m³ sobre
los mismos targets observados. `mae` y `rmse` agrupan todos los targets;
`macro-mae` y `macro-rmse` dan igual peso a cada estación. El CRPS escalado usa
el denominador MASE del split evaluado. En MLP/NLinear/NHITS se ordenan los cuantiles de cada lado
sin mover la mediana; se registran los cruces antes y después del ajuste. Esto
evita intervalos invertidos, **no los calibra**. `comparison.csv` compara candidatos
agregados e incluye mejoras frente a un único zero-shot del mismo modo con revisión
y configuración de inferencia compatibles.
`pairwise_comparison.csv` compara **todos contra todos**, en ambas direcciones,
para MASE/RMSSE macro, MAE/RMSE y sus variantes macro, y CRPS y CRPS escalado cuando se dispone de cuantiles. Delta = A − B:
negativo favorece A; mejora (%) = `100 × (1 − A/B)`: positiva favorece A y queda vacía si B=0.
Cambiar la escala de FlowState no excluye ningún candidato de esas comparaciones;
solo impide atribuir la diferencia exclusivamente a la adaptación si no hay un
zero-shot con la misma escala. La escala y revisión se incluyen en `comparison.csv`.
`robust-num-clients` cuenta estaciones con tres días de validación y siete de test.
Solo se publican sus métricas separadas cuando forman un subconjunto no vacío y
distinto del panel completo; no cambian el entrenamiento ni seleccionan el checkpoint.
`compare` rechaza por defecto manifests distintos y siempre rechaza paneles
incompletos. `--allow-training-differences` permite únicamente preparaciones con
firma de evaluación idéntica. Avisa si cambian entornos o presupuestos. Los
intervalos por bloques usan diferencias de MASE agrupado y son exploratorios,
no tests IID sobre targets solapados.

### Gráficas de test sin reentrenar

```bash
uv run fd-airquality plot reports/backtests/<backtest>/fold_001
# También acepta el directorio comparison o el archivo comparison.csv:
uv run fd-airquality plot reports/backtests/<backtest>/fold_001/comparison --output reports/graficas-pm25
```

Abre `index.html` en el directorio de salida (por defecto, `<comparación>/plots`).
`plot` lee una comparación ya auditada, también la de un fold individual, y
genera PNG, PDF y tablas CSV. No reentrena ni sobrescribe resultados o gráficas
existentes. Presenta MASE/RMSSE macro y, cuando están disponibles, MAE/RMSE
macro de test sin promediar semillas o rangos ni elegir candidatos por su
puntuación de test. Las métricas no definidas se muestran como N/D.

Los cruces del mismo modelo emparejan configuraciones compatibles si hay un único
control; comprueban semilla, rango, revisión, escala de FlowState, política de
faltantes y métrica de selección cuando constan en la tabla. FLoRA y LoRA-FAIR se
comparan con **LoRA centralizado** (marcado con `*`), no con un equivalente
centralizado de su adaptación. La mejora `100 × (1 − federado / centralizado)`
favorece a federado si es positiva; queda indefinida si el denominador es cero.
`plots.json` conserva la procedencia y los avisos de `compare`. Los cruces entre
modelos son descriptivos: no aíslan el efecto de federar.

Para comparar los modos en un **backtest completo**, usa:

```bash
uv run fd-airquality plot reports/backtests/<backtest> --modes
```

La galería `<backtest>/plots_modes/index.html` empieza por el mismo modelo y
adaptación en local, centralizado, federado por estación y federado por gateways.
Incluye diferencias frente al centralizado (también por fold), gateways frente
a estaciones, Granite frente a zero-shot y una clasificación entre modelos
dentro de cada modo. Las vistas requieren los candidatos correspondientes en la
matriz. Las variantes de semilla, rango y estrategia se mantienen separadas.
El informe usa los resultados auditados de una sola ejecución, con igual peso
para cada fold evaluado; un porcentaje negativo indica menor error que la
referencia. Incluye PNG, PDF, tablas CSV y procedencia en `plots.json`. Si la
galería ya existe, usa `--output` con otro directorio.

Para las gráficas al estilo Impermanent, usa `plot --weekly`:

```bash
uv run fd-airquality plot reports/backtests/<backtest> --weekly --output reports/clasificacion-pm25
```

Se generan curvas de error y posición, mapa de calor, puntos acumulados y tabla
final para MASE/RMSSE, MAE/RMSE macro y CRPS, según el soporte. Se agrupa por semana del
**origen del pronóstico**, no por fecha de entrenamiento. Se promedian todas las
semillas por configuración (no se elige la mejor en test). Solo se asignan
puntos a un grupo fijo de candidatos con cobertura idéntica; las series sin
soporte suficiente no se convierten en ceros. El TOML principal genera estas
gráficas al terminar el backtest en `leaderboard/index.html`; se puede desactivar
con `--no-weekly-leaderboard`. `plot --weekly` no reentrena ni requiere MLflow.

### Prueba de integración con pocas estaciones

```bash
uv run fd-airquality prepare-backtest --config tests/integration/smoke.toml --folds 1
uv run fd-airquality backtest --config tests/integration/smoke.toml \
  --manifest data/smoke_backtests/<preparacion>/backtest_manifest.json \
  --num-server-rounds 1
```

Esta prueba valida la integración, **no estima el rendimiento del experimento
completo**. No compares sus puntuaciones con las de un manifest sin límite.

Varias semillas y rangos sobre las mismas ventanas:

```bash
uv run fd-airquality backtest --manifest data/backtests/<preparacion>/backtest_manifest.json \
  --models ttm-r3 flowstate-r1 \
  --adaptations lora ffa-lora flora lora-fair --seeds 42 43 44 --lora-ranks 4 8
```

Valores iniciales: `--lora-rank 4 --lora-alpha 8 --lora-dropout 0`.
Un rango excesivo falla, no se recorta. FAIR añade refinamiento de servidor. El
TOML principal usa `--fair-iterations 500 --fair-learning-rate 0.01 --fair-lambda 1`.
Reducir iteraciones para una prueba de integración cambia el presupuesto de entrenamiento.
Con `--device cuda`, FAIR refina en la primera GPU visible del servidor una capa
cada vez, después de recibir las actualizaciones de los clientes. Los factores y
checkpoints vuelven a CPU. Se mantienen los pesos por soporte, la precisión de
los factores sin autocast, Xavier con semilla de CPU y el mismo objetivo y SGD.
Con `--device cpu` el refinamiento sigue en CPU. `stage=aggregation` muestra el
progreso y `server-aggregation-cuda` indica el dispositivo usado. El cambio de
dispositivo puede introducir diferencias de redondeo; no se promete igualdad bit a bit.

Pruebas con los checkpoints reales, incluidos gradientes y restauración:

```bash
FD_AIRQUALITY_REAL_MODELS=1 uv run pytest -q
```

Sin esa variable se omiten explícitamente las 18 pruebas con checkpoints reales; las unitarias e
integraciones de Flower con transporte local sí se ejecutan.
La suite usa CPU y oculta las GPU físicas; las comprobaciones de CUDA usan dobles
de prueba. MLflow solo se activa en sus pruebas específicas, con una base SQLite
aislada por prueba y el esquema migrado una vez por sesión. Por defecto no se
fuerza el modo determinista de PyTorch; `--deterministic 1` permite activarlo
explícitamente. Se conservan las semillas del experimento.

Para medir los casos más lentos: `uv run pytest -q --durations=20`.
Consulta [la revisión de la suite](TEST_REVIEW.md) para ver qué casos se
consolidaron y los tiempos medidos.

Validación histórica, anterior a la migración a NeuralForecast (03-11-2026):
**374 pruebas aprobadas**, incluidas
las 15 con checkpoints reales; lint correcto. La CLI completó nueve candidatos
clásicos y otros 18 en dos folds `streaming/new-only`, con Flower/Ray real en los
casos federados. TTM-R3/FLoRA completó otros dos folds y conservó su historial
acumulado de rondas 1–2 a 1–4; ambos checkpoints se restauraron y predijeron con
contexto incompleto. Se comprobaron hashes heredados, escaladores fijos y soporte
de evaluación común. Las rutas y limitaciones están en
`reports/masked_temporal_validation.json` (informe local, no versionado).
Es validación de integración en CPU, **no una comparación de precisión** ni una
validación de CUDA. No es evidencia de ejecución del nuevo protocolo.

Validación histórica del protocolo anterior: **164 pruebas**, matriz smoke de **36/36 configuraciones**
con Flower/Ray real, 36 runs MLflow finalizados y **60 checkpoints restaurados**.
El presupuesto smoke es deliberadamente mínimo: dos estaciones, dos ventanas de
entrenamiento por estación, un origen de validación y otro de test, dos rondas y
cinco iteraciones de refinamiento FAIR. No constituye una comparación de precisión.
El resultado y las rutas auditables están en `reports/final_adapter_validation.json`.
Estos resultados históricos tampoco validan el reinicio obligatorio entre folds.
No validan las ventanas enmascaradas ni el nuevo periodo de referencia de MASE/RMSSE;
para él se deben regenerar las preparaciones y volver a evaluar.

## Logs y progreso en vivo

No hace falta usar `tee`: los comandos largos escriben el log mientras trabajan,
además de mostrarlo en el terminal. Los mensajes incluyen fecha, nivel, PID e
identidad del candidato; entrenamiento y evaluación añaden estación, ronda/época
y lotes cuando corresponde. El log informa también de carga de modelos, selección
de checkpoints, descartes, fallback a CPU, errores con traceback e interrupciones.

`backtest.log` registra el arranque, el panel común, el progreso entre folds,
las señales de actividad y los avisos y errores;
`backtest.json` registra sus estados. En cada `fold_001/`, `fold_002/`,
etc., bajo `reports/backtests/<backtest>/`:

- `fold.log`: progreso del fold y de los candidatos, avisos y errores.
- `logs/case_0001.log`, etc.: detalle de cada candidato; los casos en subprocesos
  incluyen su salida combinada de stdout/stderr. Sus TOML efectivos quedan al lado.
- `runs/case_0001/<ejecucion>/run.log`, etc.: log propio del baseline o servidor.
- `candidates.json`: estado por caso (`pending`, `running`, `completed`, `failed`,
  `cancelled`), GPU asignada, ruta del log y resultado. Se reemplaza atómicamente
  para poder leerlo mientras se actualiza.

```bash
tail -F reports/backtests/<backtest>/fold_001/fold.log
tail -F reports/backtests/<backtest>/fold_001/logs/case_0001.log
```

`--heartbeat-seconds 60` emite un resumen periódico con etapa, contadores, tiempo
transcurrido y tiempo desde el último evento. **Es una señal de actividad del
monitor, no una prueba de avance del entrenamiento ni una estimación de finalización.**
El mismo intervalo limita los mensajes intermedios por lotes. Se puede reducir,
por ejemplo con `--heartbeat-seconds 15`, o ajustar el nivel mediante
`--log-level DEBUG|INFO|WARNING|ERROR` (predeterminado `INFO`). También son opciones
de `[run]` en el TOML; para preparar datos pertenecen a `[prepare-backtest]`.

Los baselines independientes guardan `run.log` en su directorio de resultados.
`simulate` conserva el flujo real de Flower en `flower.log`, además del `run.log`
del servidor y `clients/client_000.log`, etc., para el detalle de los clientes.
Su auditoría y logs previos al lanzamiento quedan en `.flwr/launches/<lanzamiento>/`;
el flujo se copia a los resultados al completar la simulación. `prepare` y
`prepare-backtest` escriben en `<output>/logs/prepare_<sello>/run.log` y, si
terminan correctamente, lo copian a `prepare.log` junto al manifest generado.
Si fallan, la CLI muestra la ruta del log original.

En `prepare-backtest`, `INFO` muestra el calendario, los cortes y el soporte real
por fold. `WARNING` avisa si se reduce el histórico inicial o se acorta la
validación o el test para que quepan. `CRITICAL` aborta si no caben los mínimos
o si el panel común no alcanza `min-stations` (una estación con selección explícita).
El backtest también comprueba el mínimo antes de entrenar, tras excluir estaciones
sin métrica de validación definida. El aviso de demasiados folds indica
cuántas horas hacen falta y el máximo **teórico**; la disponibilidad real de
ventanas puede reducirlo. Con `DEBUG` se muestra también la cobertura horaria
por estación y el ajuste de las duraciones al stride.

Un fallo cancela los casos activos y pendientes antes de iniciar otro modo; no
genera una comparación parcial como si estuviese completa. Al interrumpir Flower,
el launcher solicita detener su `run_id` con la CLI nativa, sin apagar SuperLink
ni otras ejecuciones. Si esa solicitud falla, el error se conserva en el log.

## MLflow

MLflow está instalado y **activo por defecto** en los candidatos del backtest y en ejecuciones individuales.
Con los directorios estándar usa SQLite en `reports/mlflow.db`, sin requerir un
servidor. La ruta efectiva y el ID de cada ejecución quedan en `mlflow.json`.

```bash
uv run mlflow ui --backend-store-uri sqlite:///reports/mlflow.db --host 127.0.0.1 --port 5000
```

Abre `http://127.0.0.1:5000` y el experimento `fd-airquality-backtests` para
backtests nuevos. `fd-airquality` sigue siendo el predeterminado para ejecuciones
individuales y puede contener backtests históricos. Los runs tienen nombres legibles y
la etiqueta `candidate` (modelo, modo, adaptación y estrategia federada). Los
candidatos del backtest añaden `backtest` (contaminante y hora de inicio UTC)
y `fold` (número de corte). Por ejemplo:

```text
tags.backtest = 'PM25 | 2026-11-04 09:18:36 UTC' AND tags.fold = '1' AND tags.candidate = 'PatchTST-FM-R2 | federado | LoRA-FAIR | FedAvg'
```

Usa `params.seed` y, para adaptadores LoRA, `params.lora_rank` para distinguir
variantes del mismo método. También puedes filtrar por las etiquetas `model`,
`mode`, `adaptation` y el parámetro `output_dir`.

Compara `test/macro-mase`, `test/macro-rmsse`, `test/macro-mae`, `test/macro-rmse`, `test/crps`,
`test/macro-scaled-crps` y `runtime/wall-seconds`.
Se conserva el historial agregado de validación, CRPS/WIS si hay cuantiles, la
selección del checkpoint global cuando corresponde, y el coste de entrenamiento
y agregación. Para FAIR se registran `train/server-aggregation-seconds` y
`train/server-aggregation-cuda` por ronda de agregación.

Solo se indexan parámetros relevantes y aplicables al candidato. La configuración
completa se conserva en `run.json`, y los diagnósticos globales en
`round_metrics.csv` y `resource_metrics.json`. La auditoría por estación
(`station_metrics.csv`) se queda local para verificar el panel y sumar entre
folds: no se adjunta ni se crean métricas `station_…` en MLflow. No hay autologging
ni se suben NPZ, series, predicciones individuales o escaladores. No se renombran
directorios ni se modifican ejecuciones históricas.

Al activar `weekly-leaderboard`, busca `tags.kind = 'backtest-summary'`: un
único run guarda las figuras y los CSV agregados de todo el backtest. No
publica pronósticos individuales ni tablas de calibración por estación.

RSS es un máximo de vida del proceso, no memoria exclusiva del modelo; el payload
no incluye cabeceras Flower ni tráfico de red. MLflow está fijado a **3.17.2**.
Los contadores de payload corresponden al entrenamiento, no a distribuciones de
evaluación ni descargas Hugging Face. El tiempo del coordinador cubre el bloque
de ejecución, no la preparación ni la carga inicial de metadatos previa.

Para elegir almacenamiento, experimento o servidor existente:

```bash
uv run fd-airquality backtest --manifest data/backtests/<preparacion>/backtest_manifest.json \
  --mlflow-tracking-uri sqlite:///reports/mlflow.db --mlflow-experiment comparacion-pm25
uv run fd-airquality simulate --mlflow-tracking-uri http://127.0.0.1:5000
```

Con `--output-dir` personalizado, el SQLite predeterminado se coloca en el
directorio padre de esa ruta; fija `--mlflow-tracking-uri` para reunir resultados
en un mismo almacenamiento. Para experimentos SQLite nuevos, los artefactos se
guardan en `mlflow-artifacts/` junto al SQLite (por defecto `reports/mlflow-artifacts/`).
Los experimentos existentes conservan la ubicación que ya tienen registrada.
El backtest no sube pesos por defecto; usa `--mlflow-log-models 1` (o
`mlflow-log-models = 1` en `[backtest]`) para publicarlos. En ejecuciones
individuales usa `--mlflow-log-models 0` para desactivar la subida de pesos.
`--mlflow-tracking-uri disabled` desactiva MLflow.
Los errores de entrenamiento marcan la ejecución como `FAILED`.
El coordinador inicializa el experimento antes de lanzar candidatos concurrentes;
cada candidato mantiene su propio run. `run.log` se adjunta como artefacto al cerrar
el bloque de tracking; no se sincroniza línea a línea. Para seguir el log en vivo,
usa los archivos locales. Los logs detallados de actores Ray se conservan localmente.

## Resultados y auditoría

`prepare-backtest` crea una familia nueva bajo `data/backtests/`, con un
`backtest_manifest.json` que apunta a los manifests de cada fold. La familia
guarda `prepare.log` al ejecutar la CLI y `quality_exclusions.csv` si el
control de calidad externo está activo. Cada fold guarda:

- `manifest.json`: identidad, protocolo, hashes y metadatos de cada cliente; sin mediciones ni escaladores.
- `clients/000/series.npz`, etc.: serie e índices de ventanas **locales** a cada estación.
- `stations.csv`, `blocks.csv`, `excluded_stations.csv`: fragmentación, soporte y exclusiones.
- `retention.json`: ventanas y horas únicas retenidas respecto al entrenamiento
  disponible antes del corte, antes de cualquier límite de prueba.

Los manifests con ventanas enmascaradas usan `schema_version=5`; la referencia
estricta conserva el esquema 4. Ambos registran hashes del código local de
preparación. Guardan límites y recuentos de pares de referencia para validación y
test; los denominadores permanecen en los NPZ locales, separados por split.
Las preparaciones antiguas incompatibles deben regenerarse; no se
modifican ni se sobrescriben. Los resultados históricos se conservan.

Preparación histórica de otros contaminantes (ya no admitidos), verificada el
29-10-2026, contexto 90, calendario global y calidad causal predeterminados, sin
límite de entrenamiento. Estos recuentos no corresponden a PM25:

| Contaminante | Estaciones elegibles | Ventanas de entrenamiento | Retención de ventanas anteriores al corte |
| --- | ---: | ---: | ---: |
| NO₂ | 24 | 296.211 | 93,20 % |
| O₃ | 23 | 293.528 | 93,72 % |
| CO | 24 | 361.426 | 95,41 % |

Estos son recuentos de soporte, **no resultados de precisión**. El resumen auditable
local queda en `reports/global_context90_preparation.json`; no se distribuyen los
datos mediante Git. El cambio a calidad causal explica las diferencias frente a
estimaciones hechas con el filtrado retrospectivo anterior.

Cada simulación escribe un directorio nuevo bajo `reports/federated/`:

- `run.json`: configuración, manifest y versiones efectivas del entorno de ejecución.
- `run.log`: progreso, avisos, errores e interrupciones del servidor o baseline.
- `flower.log`, `clients/client_000.log`, etc.: flujo de Flower y logs de clientes en simulaciones.
- `excluded_stations.csv`: descartes en ejecución y sus motivos; vacío con cabecera si no hay ninguno.
- `runtime_manifest.json`: panel efectivo cuando hay descartes, sin copiar ni modificar los NPZ.
- `round_metrics.csv`: métricas y diagnósticos agregados por ronda.
- `station_metrics.csv`: auditoría local del soporte y de la agregación temporal.
- `best_model.pt`: pesos usados para test; corresponden al ajuste seleccionado o al modelo global vigente.
  La ronda cero se reserva para referencias sin ajuste.
- `last_model.pt`: pesos de la última ronda de entrenamiento.
- `test_metrics.json`: evaluación final agregada del checkpoint elegido por validación.
- `mlflow.json`: URI, experimento e ID de seguimiento, salvo que esté desactivado.
- `resource_metrics.json`: tiempo del coordinador y máximo RSS de su proceso.

Los baselines generan el mismo esquema CSV/JSON bajo `reports/non_federated/`;
el modo local guarda además un checkpoint por estación. Bajo `reports/backtests/`,
cada backtest guarda la comparación individual en `fold_NNN/comparison/` y el
resumen entre folds en `cv_fold_mean.csv` para `--stage evaluation`, además de
`temporal_comparison.csv` con los resultados de todos los casos evaluados.
`temporal_exclusions.csv` audita el panel común y `backtest.json` registra el
estado de los folds. Un fallo detiene el backtest y queda marcado; no se omiten
combinaciones silenciosamente.
Cada caso usa `runs/case_<numero>/` dentro de su fold. El bloque `execution`
de `run.json` registra PID y `CUDA_VISIBLE_DEVICES`; el dispositivo efectivo sigue
en `settings.device`. Por defecto, el backtest solo guarda los checkpoints
seleccionados para test (`*best_model.pt`). Usa `--save-last-model 1` (o
`save-last-model = 1` en `[backtest]`) para guardar también `*last_model.pt`.

Los artefactos locales son necesarios para aplicar la normalización del cliente;
el checkpoint central no contiene sus medias ni desviaciones. Los pesos se pueden
restaurar con `fd_airquality.models.restore_checkpoint(path)`. FFA conserva A
congelada y FLoRA toda la historia acumulada; los factores de la última ronda no
bastan. No se implementa reanudación automática de rondas interrumpidas.

## Implementación independiente

Los cargadores CSV/UPCT, el preprocesado horario y de congelados, la segmentación,
el holdout y la validación, MASE/RMSSE y los helpers de artefactos están en
`src/fd_airquality/`. No hay imports, búsqueda de checkouts ni modificaciones de
`sys.path` para usar otro proyecto. Los hashes del código local utilizado se
guardan en el manifest; los clientes y baselines rechazan preparaciones tras un
cambio de ese código.

Los CSV locales son una copia física, no enlaces a otro directorio. `prepare`
los lee sin alterarlos. `data/` y `reports/` siguen excluidos de Git: para ejecutar
el proyecto en otra máquina hay que transferir los datos además del código y
volver a preparar allí los artefactos, que contienen rutas absolutas.

Se conserva el pin `torch==2.11.0+cu128` y su índice de uv.
Todos los clientes de una ejecución comparten arquitectura y agregan pesos PyTorch.
MLP/NLinear/NHITS llaman a las arquitecturas, normalización, parser y pérdidas
del paquete NeuralForecast fijado a un commit. La conexión con Flower usa ventanas
externas auditadas y AdamW propio, no un Trainer de Lightning anidado.
Las pruebas contrastan también pronósticos contra `NeuralForecast.cross_validation`.
No se promedian escaladores ni optimizadores. Para TTM-R3 se instala `granite-tsfm`
desde un commit fijado, porque la versión PyPI 0.3.10 aún no implementa R3.

Flower crea además un entorno aislado por ejecución e instala sus dependencias
con **uv**. Su bundle no transporta `uv.lock`; esa resolución puede diferir del
entorno de desarrollo. Consulta las versiones efectivas en `run.json` antes de
comparar ejecuciones; el lock raíz fija el entorno de desarrollo.
Pandas está fijado también en `pyproject.toml` para evitar que el runtime de Flower
salte a otra versión mayor al evaluar los mismos resultados.

## Restricciones importantes

- **Nunca se compacta el calendario ni se pegan fragmentos.** El protocolo `masked`
  conserva los huecos y el adaptador trata el contexto; los targets nunca se imputan.
- Todas las estaciones mantienen su identidad y su distribución natural; no hay particionado IID.
- `window` calcula estadísticas solo con el contexto observado de cada origen.
  `fixed` usa únicamente el prefijo inicial autorizado y verifica su identidad.
- El servidor recibe pesos, errores agregados y recuentos, **no series ni predicciones individuales**.
  Con SecAgg+ recupera el promedio de los pesos a partir de contribuciones enmascaradas.
- Es una simulación con aislamiento lógico en un mismo sistema de archivos: **no garantiza privacidad formal**.
- El protocolo predeterminado impide futuro cruzado entre estaciones mediante
  cortes globales. No garantiza ausencia de contaminación en el preentrenamiento externo.
- El filtrado causal marca rachas no nulas desde la sexta lectura repetida. Los
  ceros usan otro umbral: se conservan las primeras 23 horas observadas y se
  descarta desde la 24.ª; los huecos pausan el contador y no se rellenan. No se
  borran retrospectivamente las primeras horas usando lecturas futuras. Cambia la cobertura.
- El modo histórico exige `--split-mode station --quality-mode retrospective`;
  `--validation-hours` y `--test-hours` determinan el holdout solo en ese modo.

El protocolo enmascarado y temporal está en [TEMPORAL_EVALUATION.md](TEMPORAL_EVALUATION.md).
[PROTOCOL.md](PROTOCOL.md) conserva los detalles de la referencia estricta y de
los algoritmos federados; sus restricciones de continuidad no definen `masked`.

## Paquetes adicionales útiles

- **Ray** ya viene con `flwr[simulation]`: administra los clientes virtuales y sus recursos.
- **Flower Datasets no hace falta**: los clientes ya están definidos por estaciones reales;
  repartir aleatoriamente estos datos sería incorrecto.
- **Opacus** sería útil si se exige privacidad diferencial, pero requiere definir el
  presupuesto y la unidad protegida. No está instalado ni activado.
- **MLflow** ya está integrado para registrar y comparar los experimentos, sin
  sustituir los CSV/JSON auditables.
