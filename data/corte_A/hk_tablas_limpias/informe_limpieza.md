# Informe de limpieza · HKTelemetry

Generado el 2026-12-01 22:26 con `etl_hktelemetry.ipynb`.

## Resultado
- Sesiones: 45 en bruto → 36 usables (9 de prueba, 0 incompletas o dañadas, 0 duplicadas).
- Visitas: 2,832 en total · 2,727 válidas según colab_tablas → **2,515 válidas tras la limpieza**.
- Jugadores: 5 · salas: 327 · horas de juego válidas: 20.0.

## Visitas excluidas por la limpieza (sobre las válidas de colab_tablas)
- control bajo (< 30%: tiendas, diálogos, bancos): 202
- AFK (jugador inactivo): 4
- paso instantáneo (< 1 s): 3
- salida por muerte sin muerte registrada: 3

## Correcciones
- enemy_spawn de entrada reasignados a su visita y sala: 13,683 eventos (de 13,683 sin visita)
- dispositivo de entrada vacío: 112 visitas (relleno con el de la sesión o del jugador)
- tasas infinitas: 0 valores (pasan a NaN)

## Reglas y umbrales
- Paso instantáneo: < 1 s · control bajo: < 30% del tiempo con el héroe aceptando controles.
- AFK: ≥ 30 s y ≥ 25% de la visita sin inputs durante más de 20 s seguidos.

## Catálogo de salas (salas_hktelemetry.zip)
- El zip traía un catálogo de 329 salas con 1,565 visitas observadas. Se ha reconstruido con su `scene_features.py` sobre las 36 sesiones usables: **339 salas** (337 jugables) y 2,768 visitas observadas.
- Salas que solo estaban en el zip (sesiones de prueba o fuera del inventario): Deepnest_02.
- Salas nuevas respecto al zip: 11.
- Enemigos: 2,110 en total, 10 con vida centinela fuera de los recuentos.
- Columnas `sala_*_otros` en `visits`: peligros, tamaño y rompibles vistos por otros jugadores; las tienen el 88% de las visitas válidas.
