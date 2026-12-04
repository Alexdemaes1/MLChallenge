# Datos: captura, ETL y tablas de cada experimento

Este documento explica de dónde salen los datos del trabajo y cómo se llega a la tabla que analiza cada experimento. Cómo están organizados los ficheros de `data/` se cuenta en [`data/README.md`](../data/README.md).

## 1. Captura: el mod HKTelemetry

*Hollow Knight* no exporta datos de partida, así que el dataset es propio. Lo grabamos con [HKTelemetry](https://github.com/Alexdemaes1/HKTelemetry), un mod escrito para este proyecto que se engancha al motor del juego (versión 1.5.78) y registra lo que ocurre sin alterarlo. Tiene:
- un esquema de datos documentado y versionado ([`docs/schema.md`](https://github.com/Alexdemaes1/HKTelemetry/blob/main/docs/schema.md) del repositorio del mod);
- un reloj de juego activo (`t_game`) que excluye pausas, menús y cargas;
- contadores para detectar pérdidas de datos;
- una medida de su propio coste, para descartar que afecte al rendimiento;
- un validador que comprueba cada sesión.

Una **sesión** va de cargar la partida a «Guardar y salir» y genera cuatro fuentes:

| Fuente | Contenido |
|---|---|
| `session.json` | Experiencia previa del jugador (horas y logros en Steam), progreso al empezar y al acabar, contadores de calidad |
| `events` | Un evento por línea: entradas y salidas de sala con su motivo, golpes dados y recibidos, enemigos, muertes, cambios de estado de la partida |
| `frames` | Muestra a 60 Hz de posición, velocidad, vida, alma, estado del personaje y botones pulsados |
| `inputs` | Cada pulsación y suelta de botón |

El mod se instala con un doble clic y sube cada sesión al terminar, así que participar no exige conocimientos técnicos. Se publicó el 22/11/2026 y lo jugaron de forma voluntaria compañeros y conocidos, informados de qué se registraba. Las sesiones llegaron hasta el 01/12/2026.

## 2. ETL común: `notebooks/00_ETL_HKTelemetry.ipynb`

La ETL es común a todo el equipo:
1. **Reconstruye** cada sesión a partir de los fragmentos subidos.
2. **Valida** y descarta solo lo inutilizable: ficheros corruptos, formato antiguo o menos de 30 s de juego. Guarda el motivo de cada descarte en `etl_log.csv`.
3. **Anonimiza.** El nombre y los identificadores de cuenta se sustituyen por códigos `P01`–`P06`, y al final se comprueba que no queda ningún identificador original.
4. **Guarda** `sessions.csv`, `events.parquet`, `players.csv`, `etl_log.csv` y, para cada sesión, sus `frames`, `inputs` y `events` en Parquet.

Es incremental: al llegar sesiones nuevas solo procesa lo que ha cambiado. Su salida del 01/12/2026 es `data/processed/` (el corte B). Solo la puede ejecutar el equipo, porque los datos en bruto no están anonimizados. Para reproducir el trabajo no hace falta, porque la copia anonimizada viene con el repositorio.

## 3. Volumen y desbalance

La ejecución del 01/12/2026 reúne 42 sesiones de 6 jugadores. De ellas, 39 son válidas: unas **24,7 horas de juego**, 408.000 eventos, 6,2 millones de muestras de frames y 772.000 pulsaciones.

| Jugador | Sesiones | Horas jugadas | Horas previas en Steam | Logros |
|---|---|---|---|---|
| P01 | 1 | 0,5 | 30,6 | 44 |
| P02 | 3 | 2,1 | 2,0 | 3 |
| P03 | 1 | 1,6 | 125,2 | 63 |
| P04 | 1 | 0,2 | — | — |
| P05 | 20 | 10,8 | 222,0 | 51 |
| P06 | 13 | 9,4 | — | 21 |

El reparto es muy desigual: **P05 y P06 suman el 82 % de las horas**. Un modelo puede aprender los hábitos de una persona en lugar del diseño de las salas. Por eso, siempre que la unidad es una visita o un momento de juego, se valida dejando un jugador fuera y se dan las métricas por jugador.

## 4. Dos cortes de datos

El dataset creció mientras desarrollábamos el trabajo, y los experimentos se cerraron sobre dos versiones congeladas:

| Corte | Contenido | Carpeta | Experimentos |
|---|---|---|---|
| **A · 29/11/2026** | 36 sesiones de 5 jugadores (P02–P06) | `data/corte_A/` | 20, 30 y 40 |
| **B · 01/12/2026** | 39 sesiones válidas de 6 jugadores | `data/processed/` | 10 y la pipeline |

En el corte A, P05 aporta el 49 % de las visitas a sala, P06 el 31 %, P03 el 10 %, P02 el 9 % y P04 menos del 1 %. El corte B contiene 34 de las 36 sesiones del corte A. Las otras dos, de 13 y 15 s de juego, las descarta la ETL del 01/12 por no tener juego. **Las cifras de experimentos con cortes distintos no se comparan entre sí.**

## 5. De los datos a la tabla de cada experimento

Los experimentos 20, 30 y 40 no parten directamente de la salida de la ETL. Parten de tablas por visita y por sala generadas a partir del corte A, y cada autor preparó la suya. La sección 9 de `00_ETL_HKTelemetry.ipynb` lo comprueba leyendo cada tabla desde `data/`.

| Exp. | Corte | Tabla de partida | Cómo se obtiene | Unidad · tamaño |
|---|---|---|---|---|
| 10 | B | `data/processed/`: `frames`, `inputs` y `events` de cada sesión | Salida directa de la ETL. Las ventanas de 10 s se construyen en el notebook y con `python -m pipeline.cli build` | ventana de 10 s · 5.748 (4.918 de combate, de 1.661 visitas a 301 salas) |
| 20 | A | `data/corte_A/hk_tablas_limpias/`: `visits.csv`, `salas_catalogo.csv`, `rooms.csv` | Tablas limpiadas por Rodrigo. El proceso está en `informe_limpieza.md` y las columnas, en `diccionario.csv`. Usa las visitas con `valid = True` | sala con ≥ 3 visitas · 237 (2.515 visitas válidas) |
| 30 | A | `data/corte_A/salas_hktelemetry/` (`rooms.csv`, `room_enemies.csv`) y `data/corte_A/hk_tablas_ligeras/visits.csv` | Catálogo de salas y enemigos que exportó Carles con `scene_features.py` (incluido en la carpeta) y visitas del corte A. Usa las visitas válidas de las salas jugables del catálogo | sala · 325 (2.700 visitas válidas, 82 muertes) |
| 40 | A | `data/corte_A/dataset_S8_supervivencia_sala.csv` | Construida por Christian cruzando visitas, catálogo de salas y jugadores del corte A, con las visitas de duración positiva. Se usa tal cual | visita · 2.763 (44 columnas) |

**Por qué no cuadran los recuentos de visitas.** Cada experimento aplica su propio criterio de visita válida sobre las mismas 2.832 visitas del corte A:
- 2.727 son válidas según la tabla de visitas común (`valid_colab`).
- 2.515 siguen siéndolo tras la limpieza de Rodrigo (`valid`).
- 2.700 caen en las salas del catálogo de Carles.
- 2.763 tienen duración positiva (Christian).

## 6. Lo que dice la exploración

La exploración inicial dejó cuatro hechos que condicionan el modelado:

1. **La visita a una sala es la unidad natural**, y la mayoría de las visitas son cortas: la mediana dura 15 s y el 75 % dura menos de 32 s, con una cola que llega a casi 8 minutos. Las duraciones se trabajan en escala logarítmica.
2. **Las muertes son raras.** Alrededor del 3 % de las visitas terminan en muerte, así que cualquier modelo de riesgo trabaja con muy pocos positivos.
3. **El 91,5 % de las visitas acaba cruzando una puerta.** El resto se interrumpe por muerte, viaje rápido o cierre de sesión. En las salas con jefe esa interrupción sube al 35,5 %.
4. **Las salas son muy heterogéneas.** La mayoría no tiene enemigos, unas pocas concentran decenas y hay 131 tipos de enemigo distintos.

## 7. Preprocesamiento y fuga de información

- Los modelos basados en distancias reciben variables **estandarizadas**: sin ello, dos variables concentrarían el 61 % de la distancia entre salas.
- Los recuentos y duraciones muy asimétricos se comprimen con **logaritmo**.
- La zona del mapa se codifica con **variables binarias**.
- Los valores ausentes se imputan con la **mediana**.
- En los modelos supervisados, la imputación, el escalado y la codificación se ajustan **solo con los datos de entrenamiento** de cada partición.

Para evitar fugas de información:
- El modelo de permanencia (40) solo usa lo que se conoce al entrar en la sala.
- El de riesgo (30) solo usa características de diseño de la sala.
- Las variables que identifican al jugador (horas de experiencia, logros, dispositivo) quedan fuera, para que ningún modelo memorice quién juega.
