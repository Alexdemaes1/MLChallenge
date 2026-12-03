# Datos

Los datos no están en el repositorio. Esta carpeta se rellena al descargarlos o al ejecutar la ETL.

## Origen

Telemetría de partidas reales de *Hollow Knight* grabada con el mod [HKTelemetry](https://github.com/Alexdemaes1/HKTelemetry). El formato de cada sesión está en [`docs/schema.md`](https://github.com/Alexdemaes1/HKTelemetry/blob/main/docs/schema.md) del repo del mod. Los tiempos van siempre en `t_game`, que excluye pausa, menús y cargas.

## Cómo obtenerlos

*Pendiente:* los datos procesados y anonimizados se publicarán como release de GitHub de este repositorio y se descargarán con la pipeline (`download`). Las instrucciones exactas se añadirán aquí.

La ETL desde los datos en bruto (`notebooks/00_ETL_HKTelemetry.ipynb`) solo la puede ejecutar el equipo: lee una carpeta privada con datos sin anonimizar.

## Estructura

```
data/
├── processed/                    salida de la ETL, anonimizada (jugadores P01–P06)
│   ├── sessions.csv              una fila por sesión válida
│   ├── events.parquet            todos los eventos; el payload en columnas p.*
│   ├── players.csv               volumen y experiencia por jugador
│   ├── etl_log.csv               estado y motivo de cada sesión
│   └── sessions/<session_id>/    frames.parquet (60 Hz), inputs.parquet, events.parquet
├── corte_A/                      tablas congeladas del 29/11/2026 (experimentos 20, 30 y 40)
│   ├── hk_tablas_limpias/        tablas por visita, sala y sesión de Rodrigo (experimento 20)
│   └── dataset_S8_supervivencia_sala.csv    una fila por visita (experimento 40)
├── tablas/                       tablas que construye la pipeline (`build`), p. ej. ventanas_10.parquet
├── raw/  private/  drive_mirror/ solo en local, sin anonimizar: nunca se suben
```

**Dos cortes de datos.** El dataset creció mientras se hacía el trabajo. Los experimentos 20, 30 y 40 usan el corte A (29/11/2026: 36 sesiones de 5 jugadores, en `corte_A/`); el experimento 10 y la pipeline usan el corte B (01/12/2026: 39 sesiones válidas de 6 jugadores, en `processed/`).
