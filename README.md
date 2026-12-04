# ML Challenge · HKTelemetry

**Cuatro herramientas de machine learning para que un estudio de videojuegos analice y testee sus niveles**, construidas sobre telemetría de partidas reales de *Hollow Knight* grabada con un mod propio, [HKTelemetry](https://github.com/Alexdemaes1/HKTelemetry).

Trabajo en equipo del módulo *Aprendizaje Supervisado y No Supervisado* del Máster en Inteligencia Artificial (Universidad Europea de Valencia, curso 2026/2027). Autores: Alex De Maria, Carles Gozalbes, Christian Rivera y Rodrigo Chemite.

## El problema

Probar un nivel es caro. Para saber si una sala es demasiado difícil, si retiene al jugador más de lo previsto o si se juega igual que la anterior, un estudio necesita horas de *playtesting* con personas reales. Si el juego registra lo que ocurre en cada partida, parte de esas preguntas se pueden responder con datos.

Desarrollamos un mod de telemetría para *Hollow Knight*, recogimos partidas de seis jugadores y, sobre esos datos, construimos cuatro herramientas. Cada una responde a una pregunta que se haría un diseñador de niveles:

| Exp. | Herramienta | Tipo | Pregunta del diseñador | Autor |
|---|---|---|---|---|
| 10 | Comportamiento según la situación | No supervisado · clustering | ¿Qué estilos de juego aparecen y qué los provoca? | Alex De Maria |
| 20 | Tipos de sala | No supervisado · clustering | ¿Qué familias de salas hay y en qué se diferencian? | Rodrigo Chemite |
| 30 | Riesgo de muerte por sala | Supervisado · regresión | ¿Me he pasado de difícil en esta sala? | Carles Gozalbes |
| 40 | Tiempo de permanencia en sala | Supervisado · análisis de supervivencia | ¿Cuánto retiene esta sala al jugador? | Christian Rivera |

Las herramientas sirven para **priorizar qué salas revisar**, no para sustituir el *playtest*. Partimos de tres limitaciones: los datos son de un solo juego, los jugadores son pocos y muy desiguales en volumen, y la telemetría mide dificultad y fricción, no diversión.

## Resultados

| Exp. | Modelo | Métrica principal | Comparación |
|---|---|---|---|
| 10 | K-means, k = 5 estilos | Silueta 0,23 · estabilidad 0,95 | Mezcla gaussiana y Ward coinciden a medias (ARI 0,53 y 0,60) |
| 20 | K-means, k = 4 tipos de sala | Silueta 0,13 · estabilidad 0,61 | HDBSCAN no confirma los tipos (ARI −0,01) |
| 30 | XGBoost logístico (elegido por CV) | Brier en test 0,0278 con tipos de enemigo | Tasa global 0,0292 · mejor en test: CatBoost 0,0246 |
| 40 | Random Survival Forest | C-index 0,683 dejando un jugador fuera | RF que ignora la censura 0,647 · Cox 0,614 |

- **Hay señal en los cuatro experimentos, pero modesta.** El diseño de una sala anticipa algo de su riesgo y de su tiempo de permanencia, y los modelos de árboles superan con claridad a los lineales. Saber qué enemigos hay, y no solo cuántos, mejora la estimación del riesgo.
- **Jugar agresivo sale más caro**, también dentro de cada jugador: el estilo agresivo recibe daño en el 41 % de sus ventanas, frente al 24 % del estilo móvil.
- **Ni los tipos de sala ni los estilos son categorías naturales.** Son zonas de un continuo que K-means divide de forma útil, y dependen de los dos jugadores con más datos.

El informe del trabajo está en [`docs/Informe_ML_Challenge_HKTelemetry.pdf`](docs/Informe_ML_Challenge_HKTelemetry.pdf). En él, los experimentos 10, 20, 30 y 40 aparecen numerados del 1 al 4. El detalle de cada experimento, con tablas y figuras, está en [`docs/experimentos.md`](docs/experimentos.md).

## Datos

El dataset es propio. El mod [HKTelemetry](https://github.com/Alexdemaes1/HKTelemetry) registra, en cada sesión, los eventos de juego (entradas y salidas de sala, golpes, enemigos, muertes), una muestra a 60 Hz del estado del personaje y cada pulsación de botón. Las partidas se recogieron entre el 22/11 y el 01/12/2026.

Sale de la ETL común (`notebooks/00_ETL_HKTelemetry.ipynb`): 39 sesiones válidas de 6 jugadores, unas 24,7 h de juego, 408.000 eventos y 6,2 millones de muestras de frames. Los jugadores están anonimizados como `P01`–`P06`, y P05 y P06 suman el 82 % de las horas.

El dataset creció mientras hacíamos el trabajo, así que **hay dos cortes de datos**:

| Corte | Contenido | Carpeta | Experimentos |
|---|---|---|---|
| A · 29/11/2026 | 36 sesiones de 5 jugadores | `data/corte_A/` | 20, 30 y 40 |
| B · 01/12/2026 | 39 sesiones válidas de 6 jugadores | `data/processed/` | 10 y la pipeline |

Las cifras de experimentos con cortes distintos no se comparan entre sí.

**Los datos vienen con el repositorio**, en una copia fija y anonimizada, y no hay que descargar nada. Más detalle en [`data/README.md`](data/README.md) (ficheros) y en [`docs/datos.md`](docs/datos.md) (captura, ETL, tablas de cada experimento y exploración).

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── data/                      copia fija anonimizada: processed/ (corte B) y corte_A/
├── notebooks/                 el trabajo, con las salidas ejecutadas
│   ├── 00_ETL_HKTelemetry.ipynb        ETL común y mapa de las tablas de cada experimento
│   ├── 10_comportamiento.ipynb
│   ├── 20_tipos_de_sala.ipynb
│   ├── 30_riesgo_de_muerte.ipynb
│   └── 40_permanencia_en_sala.ipynb
├── pipeline/                  los cuatro experimentos como proceso estándar (build · train · predict)
│   ├── cli.py
│   ├── config.py
│   └── experimentos/          comportamiento.py · tipos_sala.py · riesgo.py · permanencia.py
├── results/                   métricas y figuras de cada experimento
├── models/                    modelos que guarda la pipeline (no se versionan)
└── docs/                      informe en PDF, datos.md y experimentos.md
```

Todos los notebooks tienen la misma estructura:
- una ficha inicial: autor, tipo, pregunta, datos, unidad de análisis, modelos, validación, métrica y fecha de ejecución;
- las secciones introducción, datos, metodología, modelos, resultados y conclusiones.

## Cómo reproducirlo

Requiere **Python 3.12 o 3.13**: con 3.14 o posterior algunas de las librerías fijadas no se instalan.

```bash
git clone https://github.com/Alexdemaes1/MLChallenge.git
cd MLChallenge
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Windows (PowerShell):

```powershell
git clone https://github.com/Alexdemaes1/MLChallenge.git
cd MLChallenge
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # si PowerShell lo bloquea: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

### Notebooks

Se abren con `jupyter lab notebooks/` y se leen en orden numérico. Cada uno indica en su ficha el corte de datos y la fecha de ejecución.

| Notebook | ¿Se puede reejecutar desde el repositorio? |
|---|---|
| `00_ETL_HKTelemetry` | La ETL desde las sesiones en bruto, solo el equipo: los datos en bruto no están anonimizados. Su salida ya está en `data/processed/`. La sección 9 (mapa de tablas) sí se ejecuta en local. |
| `10_comportamiento` | Sí. |
| `20_tipos_de_sala` | Sí. Las cifras coinciden con la ejecución original. |
| `30_riesgo_de_muerte` | Sí, en unos 3 minutos. Las salidas guardadas son las del autor en Colab; en Windows cambian XGBoost del experimento 1 y AutoGluon, no el modelo que va al informe, como explica su sección 2. |
| `40_permanencia_en_sala` | Sí. Con scikit-survival 0.26 todo coincide salvo una configuración de la sección 4.2, como explica su ficha. |

Las semillas están fijadas (42). La sección 4.4 del notebook 30 usa AutoGluon: su primera celda lo instala si falta (`requirements.txt` lo deja comentado porque la pipeline no lo usa).

### Pipeline

`pipeline/` reproduce las transformaciones y el modelo principal de cada notebook como comandos:

```bash
python -m pipeline.cli build              # construye las tablas de los experimentos 10 y 20 en data/tablas/
python -m pipeline.cli train 10           # entrena y guarda modelo (models/) y métricas (results/)
python -m pipeline.cli train 20
python -m pipeline.cli train 30
python -m pipeline.cli train 40
python -m pipeline.cli predict 10         # predice con el modelo guardado; --entrada <tabla> para otra tabla
python -m pipeline.cli predict 20
python -m pipeline.cli predict 30
python -m pipeline.cli predict 40
```

Toda la pipeline tarda unos 2 minutos. `train` vuelve a escribir las métricas de `results/`, que deben salir idénticas a las versionadas: después, `git status` no debe mostrar cambios. `predict` deja sus predicciones en `results/<experimento>/predicciones.csv`, que no se versiona.

> **Aviso sobre el experimento 40.** El modelo final es un Random Survival Forest de 200 árboles sin límite de profundidad: `train 40` guarda en `models/` un fichero de unos **7 GB**, y `train 40`, `predict 40` y la sección 5.1 del notebook 40 necesitan unos **8 GB de RAM** libres.

Qué devuelve `predict` en cada experimento:
- **10:** el estilo de juego de cada ventana de 10 s.
- **20:** el tipo de cada sala.
- **30:** la probabilidad de morir en una visita a cada sala, con el XGBoost logístico con tipos de enemigo (sin AutoGluon).
- **40:** el riesgo relativo de cada visita, su tiempo mediano de salida y la probabilidad de haber salido a los 30 s.

`train 10` y `train 20` aceptan `--k` para fijar el número de grupos.

## Resultados guardados

| Carpeta | Contenido |
|---|---|
| `results/00_datos/` | Figura de la comprobación de la ETL |
| `results/10_comportamiento/` | `metricas.json`, `perfil_estilos.csv` y figuras del notebook |
| `results/20_tipos_de_sala/` | `metricas.json`, `tipo_por_sala.csv` y figuras del notebook |
| `results/30_riesgo_de_muerte/` | `metricas.json` de la pipeline, `brier_mae_test.csv` con la tabla final del notebook y una figura que la resume |
| `results/40_permanencia_en_sala/` | `metricas.json`, `c_index_lopo.csv` y figuras del notebook |

Las figuras de `results/*/figuras/` son las de los notebooks, y el nombre de cada fichero empieza por el número de la sección de la que sale. La excepción es la del experimento 30, que se dibujó a partir de la tabla final de su notebook.
