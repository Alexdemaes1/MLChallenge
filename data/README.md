# Datos

Esta carpeta contiene una **copia fija y anonimizada** de los datos del trabajo. Viene con el repositorio, así que basta con clonarlo para reproducir los notebooks y la pipeline. No hay que descargar nada.

## Origen

Telemetría de partidas reales de *Hollow Knight* grabada con el mod [HKTelemetry](https://github.com/Alexdemaes1/HKTelemetry). El formato de cada sesión está en [`docs/schema.md`](https://github.com/Alexdemaes1/HKTelemetry/blob/main/docs/schema.md) del repositorio del mod. Los tiempos van siempre en `t_game`, que excluye pausa, menús y cargas.

**Anonimización.** Los jugadores se identifican con los códigos `P01`–`P06`. Los identificadores de cuenta y el nombre de usuario se sustituyen por el código del jugador, y las columnas de identidad de las tablas del corte A se han eliminado. Los nombres de sesión y de visita siguen el formato `P05_20261122_184834_aaf58726`: jugador, fecha y hora de inicio y un sufijo aleatorio.

## Dos cortes de datos

El dataset creció mientras se hacía el trabajo, así que hay dos versiones congeladas:

| Corte | Fecha | Contenido | Carpeta | Lo usan |
|---|---|---|---|---|
| **A** | 29/11/2026 | 36 sesiones de 5 jugadores (P02–P06) | `corte_A/` | experimentos 20, 30 y 40 |
| **B** | 01/12/2026 | 39 sesiones válidas de 6 jugadores (24,7 h) | `processed/` | experimento 10 y la pipeline |

El corte B contiene 34 de las 36 sesiones del corte A, más las grabadas después y las de P01. Las otras dos (de 13 y 15 s de juego) las descarta la ETL del 01/12 por no tener juego; el motivo está en `processed/etl_log.csv`. En `notebooks/00_ETL_HKTelemetry.ipynb` (sección final) está el mapa completo: qué tabla usa cada experimento, de qué corte sale y cuántas filas tiene.

## Estructura

```
data/
├── processed/                        corte B: salida de notebooks/00_ETL_HKTelemetry.ipynb
│   ├── sessions.csv                  una fila por sesión válida
│   ├── events.parquet                todos los eventos; el payload en columnas p.*
│   ├── players.csv                   volumen y experiencia por jugador
│   ├── etl_log.csv                   estado y motivo de cada sesión procesada
│   └── sessions/<session_id>/        frames.parquet (60 Hz), inputs.parquet, events.parquet,
│                                     session.json y estado de la partida al empezar y al acabar
└── corte_A/                          tablas congeladas del corte A
    ├── hk_tablas_limpias/            visitas, salas, catálogo de salas y enemigos (experimento 20)
    ├── salas_hktelemetry/            catálogo de salas y enemigos del experimento 30, y scene_features.py, que lo genera
    ├── hk_tablas_ligeras/visits.csv  visitas del experimento 30: sala, si es válida y si acabó en muerte
    └── dataset_S8_supervivencia_sala.csv    una fila por visita jugable (experimento 40)
```

`data/tablas/` no se versiona: la crea la pipeline (`python -m pipeline.cli build`) con las tablas intermedias de los experimentos 10 y 20.

## Regenerar los datos

`notebooks/00_ETL_HKTelemetry.ipynb` reconstruye `processed/` a partir de las sesiones en bruto que el mod sube a una carpeta privada. Solo lo puede ejecutar el equipo: los datos en bruto no están anonimizados y la ruta se lee de la variable de entorno `HK_DRIVE_FOLDER_URL`. Para reproducir el trabajo no hace falta: basta con la copia de esta carpeta.
