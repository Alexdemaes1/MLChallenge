# Los cuatro experimentos

Cada experimento responde a una pregunta que se haría un diseñador de niveles. Dos son no supervisados (10 y 20) y dos supervisados (30 y 40). Aquí se resume cada uno: pregunta, datos, transformaciones, modelos, validación, resultados y límites. El detalle, con el código y todas las salidas, está en su notebook. De dónde sale cada tabla se cuenta en [`datos.md`](datos.md).

| Exp. | Herramienta | Tipo | Pregunta del diseñador | Hipótesis | Notebook |
|---|---|---|---|---|---|
| 10 | Comportamiento según la situación | No supervisado · clustering | ¿Qué estilos de juego aparecen y qué los provoca? | Jugar agresivo da más recompensa pero cuesta más vida, y el estilo depende más del estado con que se llega al momento que de quién juega | [`10_comportamiento`](../notebooks/10_comportamiento.ipynb) |
| 20 | Tipos de sala | No supervisado · clustering | ¿Qué familias de salas hay y en qué se diferencian? | Las salas se agrupan en pocos tipos reconocibles por cómo se juegan | [`20_tipos_de_sala`](../notebooks/20_tipos_de_sala.ipynb) |
| 30 | Riesgo de muerte por sala | Supervisado · regresión | ¿Me he pasado de difícil en esta sala? | La zona y los enemigos de una sala permiten anticipar su tasa de muerte | [`30_riesgo_de_muerte`](../notebooks/30_riesgo_de_muerte.ipynb) |
| 40 | Tiempo de permanencia en sala | Supervisado · supervivencia | ¿Cuánto retiene esta sala al jugador? | Lo que se sabe al entrar en la sala permite ordenar las visitas por duración | [`40_permanencia_en_sala`](../notebooks/40_permanencia_en_sala.ipynb) |

**Validación, común a todos.** La validación se adapta a la unidad de cada experimento:
- **La fila es una visita o un momento de juego** (10 y 40): se valida dejando un jugador fuera (*leave-one-player-out*), que es lo que ocurriría con un tester nuevo.
- **La fila es una sala** (30): se reserva un 20 % de salas como test y se ajusta con validación cruzada sobre el resto.
- **Clusterings** (10 y 20): no hay etiqueta, así que se mide la cohesión y la separación, la estabilidad ante submuestras, el acuerdo con un segundo algoritmo y la dependencia de cada jugador.

Todas las semillas están fijadas (42).

---

## 10 · Comportamiento según la situación

*Autor: Alex De Maria · corte B · notebook [`10_comportamiento.ipynb`](../notebooks/10_comportamiento.ipynb) · pipeline: `train 10`, `predict 10`*

**Pregunta e hipótesis.** Las otras tres herramientas miran la sala. Esta mira cómo se juega dentro de ella. La unidad no es el jugador ni la sala, sino el **momento**: una ventana de 10 s de juego activo dentro de una misma visita.
- **H1:** jugar agresivo da más recompensa, pero cuesta más vida que esquivar o esperar.
- **H2:** el estado con que se llega al momento, sobre todo la vida y el alma, condiciona el estilo.

**Datos y transformaciones.** Las ventanas se construyen a partir de `frames`, `inputs` y `events` de cada sesión del corte B: 5.748 ventanas, de las que se analizan las **4.918 con algún enemigo vivo en la sala**.

La decisión central es qué entra en el agrupamiento. **Las ventanas se agrupan solo por lo que hace el jugador**:
- ataques, dashes, saltos, hechizos y curaciones por segundo;
- porcentaje del tiempo en el aire;
- velocidad media;
- golpes acertados.

La vida, el alma, los enemigos, el daño recibido y las muertes quedan fuera y se usan después para interpretar los grupos. Así el coste de un estilo no forma parte de su definición y la comparación no es circular. Las tasas se comprimen con logaritmo y todas las variables se estandarizan.

**Modelos.**
- **K-means** es el modelo principal, porque su centroide se lee como el momento típico de cada estilo.
- Se compara con una **mezcla gaussiana** elegida por BIC, con un **jerárquico de Ward** y con **HDBSCAN**.
- El número de grupos sale de una regla fijada antes de mirar los resultados: el k de mayor silueta entre los que superan una estabilidad de 0,80 en 20 submuestras del 80 %. La regla da **k = 5**.
- Las hipótesis se contrastan con dos comprobaciones supervisadas: regresión logística y Random Forest, ajustados por búsqueda en rejilla y validados dejando un jugador fuera.

**Resultados.** Aparecen cinco estilos, cada uno definido por una o dos variables:

| Estilo | % ventanas | Lo define | Ventanas con daño | Muerte en 10 s | Vida al empezar | Alma al empezar |
|---|---|---|---|---|---|---|
| Móvil o esquiva | 39 % | Aire, saltos y velocidad | 24 % | 0,9 % | 82 % | 52 % |
| Agresivo | 24 % | Ataques y golpes acertados | 41 % | 3,7 % | 83 % | 60 % |
| Pasivo | 17 % | Poca acción y poca velocidad | 21 % | 2,6 % | 81 % | 51 % |
| Hechizos | 10 % | Uso de hechizos | 48 % | 3,1 % | 83 % | 68 % |
| Curación | 9 % | Uso de *focus* | 67 % | 4,0 % | 57 % | 77 % |

- **H1 se confirma.**
  - El estilo agresivo recibe daño en el 41 % de sus ventanas, frente al 24 % del móvil y el 21 % del pasivo, y la diferencia se mantiene dentro de cada jugador.
  - A cambio acierta casi cuatro veces más golpes que el móvil (0,51 por segundo frente a 0,14).
  - Añadir el estilo a un modelo que predice si se recibe daño sube el ROC AUC de 0,59–0,61 a 0,67–0,68 con un jugador fuera.
- **H2 se confirma solo en parte.**
  - Con poca vida el jugador no se vuelve pasivo, se cura: las ventanas de curación empiezan con un 57 % de vida.
  - Con más alma aumentan los hechizos y la curación.
  - Pero la situación sola predice el estilo de forma modesta (*balanced accuracy* de 0,38 frente al 0,20 del azar): el estado condiciona el estilo, no lo decide.

![Coste y estado de cada estilo](../results/10_comportamiento/figuras/5_3_coste_y_estado_de_cada_estilo_h1_y_h2_1.png)

**Evaluación.**

| Medida | Valor |
|---|---|
| Silueta | 0,233 |
| Estabilidad (ARI en submuestras) | 0,95 |
| Acuerdo con la mezcla gaussiana / con Ward (ARI) | 0,53 / 0,60 |
| ARI sin P05 / sin P06 | 0,51 / 0,67 |
| ARI sin cualquier otro jugador | > 0,92 |

**Límites.**
- Los estilos son zonas de un continuo, no tipos naturales: HDBSCAN no encuentra grupos densos claros.
- Dependen de los dos jugadores con más datos.
- El coste se mide en la misma ventana que el estilo, así que se muestra asociación, no causa.

**Para el diseñador.** El reparto de estilos de una sala es una huella que puede comparar con su intención. La zona inicial es la más agresiva (45 % de las ventanas). El Coliseo y Godhome concentran hechizos y curación, la señal de un combate que castiga.

Métricas de la pipeline: [`results/10_comportamiento/`](../results/10_comportamiento/).

---

## 20 · Tipos de sala

*Autor: Rodrigo Chemite · corte A · notebook [`20_tipos_de_sala.ipynb`](../notebooks/20_tipos_de_sala.ipynb) · pipeline: `train 20`, `predict 20`*

**Pregunta e hipótesis.** Nadie ha etiquetado las salas del juego, así que agruparlas es un problema no supervisado. La hipótesis es que las salas se agrupan en pocos tipos reconocibles por cómo se juegan.

**Datos y transformaciones.** Se usan las visitas válidas (`valid = True`, 2.515 de 2.832) de las tablas limpias del corte A. Cada sala con al menos tres visitas válidas (237 salas) se describe con **24 variables**:

| Grupo | N.º | Variables |
|---|---|---|
| Comportamiento | 10 | % del tiempo en el aire, atacando o haciendo dash; ataques y saltos por segundo; velocidad media |
| Resultado | 5 | Duración típica, daño recibido, tasa de muerte, reapariciones por peligro, descansos en banco |
| Diseño | 9 | Número y vida de los enemigos, jefe, banco, salas vecinas, tamaño, pinchos, ácido |

Se usa la **mediana** de las visitas, para que una visita anómala no arrastre la descripción. Los ausentes se imputan con la mediana y todo se estandariza.

**Modelos.**
- **K-means** forma los grupos.
- **PCA** proyecta las 24 variables en dos ejes para dibujar el mapa.
- **HDBSCAN**, basado en densidad y sin número de grupos prefijado, actúa como segunda opinión.

Los criterios clásicos no coinciden en el número de grupos: el codo sugiere 4, la silueta 3 y Calinski–Harabasz 2. Se fija una regla previa: el mayor k cuya partición se mantiene estable en 20 submuestras del 80 % de las salas (ARI medio ≥ 0,55) y sin grupos de menos del 3 % de las salas. La regla da **k = 4**.

**Resultados.** Los cuatro tipos tienen sentido de diseño:

| Tipo | Salas | Rasgos |
|---|---|---|
| Plataformeo ligero | 101 | La mitad del tiempo en el aire, 15 s de duración típica, 1 % de muertes |
| Combate | 79 | 33 s, 4,6 enemigos abatidos por minuto, 1,25 máscaras perdidas |
| Banco o descanso | 49 | 9 s, pocos enemigos y ninguna muerte |
| Jefe o arena | 8 | 65 s, 6,9 máscaras perdidas, muerte en el 41 % de las visitas |

![Mapa PCA de las salas](../results/20_tipos_de_sala/figuras/4_3_pca_mapa_de_las_salas_en_dos_ejes_1.png)

**Evaluación.**

| Medida | Valor |
|---|---|
| Variación explicada por los grupos | 31 % |
| Silueta media | 0,133 (15 salas con silueta negativa) |
| Estabilidad (ARI en submuestras) | 0,61 |
| HDBSCAN | 2 regiones densas, 11 % de ruido, ARI con K-means −0,01 |
| ARI sin P05 / sin otro jugador | 0,47 / entre 0,59 y 0,71 (sin P04: 0,99) |
| ARI sin estandarizar | 0,23 |

**Límites.**
- Las salas forman un continuo, con dos extremos claros (descanso y jefes) y una zona intermedia difusa: los cuatro tipos son un resumen útil, no categorías naturales.
- Si se prioriza la estabilidad sobre el detalle, k = 3 es más robusto (estabilidad 0,84, silueta 0,21).

Métricas y tipo de cada sala: [`results/20_tipos_de_sala/`](../results/20_tipos_de_sala/).

---

## 30 · Riesgo de muerte por sala

*Autor: Carles Gozalbes · corte A · notebook [`30_riesgo_de_muerte.ipynb`](../notebooks/30_riesgo_de_muerte.ipynb) · pipeline: `train 30`, `predict 30`*

> La pipeline reproduce el modelo que el informe da como resultado (XGBoost logístico con tipos de enemigo) con las mismas cifras: Brier 0,0233 en validación cruzada y 0,0278 en test. La búsqueda entre los 17 candidatos y AutoGluon solo están en el notebook.

**Pregunta e hipótesis.** El diseñador quiere saber si se ha pasado de difícil en una sala. La hipótesis es que la zona y los enemigos de una sala permiten anticipar su tasa de muerte.

**Datos y transformaciones.**
- **Objetivo:** proporción de visitas a una sala que terminan en muerte. Es una regresión sobre una tasa, con una fila por sala y el número de visitas como peso: una tasa calculada con cuarenta visitas merece más confianza que una calculada con tres.
- **Tamaño:** 325 salas con etiqueta, 2.700 visitas válidas y 82 muertes.
- **Partición:** 260 salas de train (2.136 visitas, 3,04 % con muerte) y 65 de test (564 visitas, 17 muertes).
- **Predictores:** solo de diseño (zona del mapa, número de enemigos, número de tipos distintos, vida total y vida máxima).
- **Segunda fase:** añade el recuento de cada uno de los 131 tipos de enemigo, para comprobar si la composición aporta información.

**Modelos.** Se comparan **17 candidatos** frente a una referencia que asigna a todas las salas la tasa global:
- lineales regularizados (Ridge, Lasso, Elastic Net);
- un árbol de decisión;
- *bagging* (Random Forest, Extra Trees);
- *boosting* (Gradient Boosting, AdaBoost, XGBoost, LightGBM y CatBoost en varias variantes).

Con pocas salas y un objetivo casi siempre igual a cero, se limita la complejidad: árboles poco profundos y hojas amplias. Cada candidato se ajusta con búsqueda aleatoria sobre cuatro particiones estratificadas, y los cinco mejores reciben una segunda búsqueda más amplia. Una tercera fase repite el ajuste de los mejores con AutoGluon, como exploración.

**Métrica.** **Brier por visita**: el error cuadrático medio de la probabilidad predicha, adecuado para un suceso raro en el que acertar la clase mayoritaria no tiene mérito. Se acompaña del MAE de la tasa por sala, en puntos porcentuales.

**Resultados.** En validación cruzada, casi todos los modelos de árboles mejoran la referencia y los lineales no. El mejor, **XGBoost logístico**, obtiene un Brier de 0,0250 frente al 0,0297 de la referencia, y 0,0241 tras el segundo ajuste (0,0233 con tipos de enemigo). En el test reservado la mejora es menor:

| Modelo | Brier sin tipos | Brier con tipos | MAE sin tipos (p. p.) | MAE con tipos (p. p.) |
|---|---|---|---|---|
| XGBoost logístico (elegido por CV) | 0,0283 | 0,0278 | 5,14 | 4,77 |
| CatBoost Ordered | 0,0272 | 0,0246 | 5,35 | 4,67 |
| LightGBM GBDT | 0,0268 | 0,0252 | 5,54 | 5,34 |
| HistGradientBoosting | 0,0293 | 0,0271 | 6,43 | 5,64 |
| Referencia (tasa global) | 0,0292 | 0,0292 | 6,88 | 6,88 |

![Brier en test por modelo](../results/30_riesgo_de_muerte/figuras/brier_test_por_modelo.png)

**Hay tres lecturas:**
1. **La composición de enemigos aporta señal.** Los cuatro modelos evaluados en ambas condiciones mejoran al añadirla, y el mejor llega a un 16 % de mejora sobre la referencia.
2. **El modelo elegido por validación cruzada no es el mejor en test.** Lo superan CatBoost y LightGBM. Con solo 17 muertes en test, las diferencias entre modelos caen dentro del ruido y no permiten declarar un ganador.
3. **La comparación con tipos de enemigo y con AutoGluon es exploratoria.** El test se consultó en más de una fase; AutoGluon obtiene un Brier de 0,0250 a 0,0266.

**Límites.** La herramienta sirve hoy para **ordenar salas por riesgo**, no para dar una probabilidad fiable de una sala concreta.

Métricas de la pipeline y tabla final del notebook: [`results/30_riesgo_de_muerte/`](../results/30_riesgo_de_muerte/).

---

## 40 · Tiempo de permanencia en sala

*Autor: Christian Rivera · corte A · notebook [`40_permanencia_en_sala.ipynb`](../notebooks/40_permanencia_en_sala.ipynb) · pipeline: `train 40`, `predict 40`*

**Pregunta e hipótesis.** El diseñador quiere saber cuánto retiene una sala al jugador. La hipótesis es que lo que se sabe al entrar en la sala permite ordenar las visitas por duración.

**Por qué supervivencia.** Predecir cuánto dura una visita parece una regresión, pero el **8,47 % de las visitas no termina cruzando una puerta**: el jugador muere, viaja o cierra la sesión. De esas visitas solo se sabe que duraron al menos lo observado. Una regresión obligaría a elegir entre dos malas opciones:
- eliminarlas, cuando son justo las de las salas más difíciles;
- tratar la muerte como una salida.

El análisis de supervivencia las trata como **observaciones censuradas**.

**Datos y transformaciones.** La tabla tiene 2.763 visitas jugables del corte A y 44 columnas. Las variables se limitan a lo conocido **al entrar en la sala**: diseño de la sala, enemigos, progreso y habilidades del jugador, momento de la sesión. Una vez codificadas son 57.

**Modelos.**
- **Random Forest de regresión** entrenado solo con las visitas completas: la referencia de lo que se consigue ignorando la censura.
- **Regresión de Cox** con penalización Ridge, que asume efectos lineales.
- **Random Survival Forest**, que admite censura y relaciones no lineales.

Después se prueban cuatro configuraciones del bosque de supervivencia: sin regularizar, regularizado, con más variables por división y con pesos que equilibran a los jugadores.

**Métrica.** **Índice de concordancia (C-index)**: mide si el modelo ordena bien las visitas de más corta a más larga respetando las censuradas. 0,5 es azar y 1 es un orden perfecto.

**Resultados**, dejando un jugador fuera:

| Jugador de test | Visitas | % censura | RF sin censura | Cox | RSF regularizado | RSF sin regularizar |
|---|---|---|---|---|---|---|
| P05 | 1.374 | 10,3 | 0,662 | 0,607 | 0,679 | 0,691 |
| P06 | 855 | 7,0 | 0,632 | 0,601 | 0,632 | 0,649 |
| P03 | 276 | 6,9 | 0,654 | 0,647 | 0,671 | 0,689 |
| P02 | 236 | 4,7 | 0,656 | 0,652 | 0,668 | 0,694 |
| P04 | 22 | 9,1 | 0,631 | 0,564 | 0,615 | 0,692 |
| **Media** | | | **0,647** | **0,614** | **0,653** | **0,683** |

- **Modelar la censura da una ventaja pequeña.** La diferencia mayor es frente al modelo lineal: la relación entre el diseño de la sala y el tiempo no es lineal.
- **La mejor configuración es la que no limita la profundidad de los árboles** (0,683). Se eligió con los mismos jugadores con los que se evalúa, así que es una estimación algo optimista.
- **Las variables que más pesan** son el tamaño de la sala, si es la primera visita del jugador y el momento de la sesión.
- **El modelo ordena mejor las salas con jefe** (C-index 0,76 sobre 217 visitas) que las normales (0,59 sobre 2.546). En las normales lo que distingue unas visitas de otras es el comportamiento dentro de la sala, que el modelo no ve.

![Curvas de supervivencia e importancia de variables](../results/40_permanencia_en_sala/figuras/5_1_explicabilidad_visual_curvas_de_supervivencia_e_importan_1.png)

**Simulación de diseño.** El notebook incluye una simulación sobre una visita concreta. Dar al jugador dash y doble salto sube la probabilidad de haber salido a los 30 s del 1,4 % al 5,2 %; duplicar la vida de los enemigos no cambia la predicción. Es un ejemplo de uso más que una evidencia: parte de una sola visita y el modelo describe asociaciones, no el efecto de un cambio de diseño.

**Límites.** El modelo solo conoce el instante de entrada. Tratar la censura mejora poco frente a ignorarla.

Métricas de la pipeline: [`results/40_permanencia_en_sala/`](../results/40_permanencia_en_sala/).

---

## Visión de conjunto

| Exp. | Modelo | Métrica principal | Comparación |
|---|---|---|---|
| 10 · Comportamiento | K-means, k = 5 | Silueta 0,23 · estabilidad 0,95 | GMM y Ward coinciden a medias (ARI 0,53 y 0,60) |
| 20 · Tipos de sala | K-means, k = 4 | Silueta 0,13 · estabilidad 0,61 | HDBSCAN no confirma los tipos (ARI −0,01) |
| 30 · Riesgo de muerte | XGBoost logístico (elegido por CV) | Brier en test 0,0278 con tipos de enemigo | Tasa global 0,0292 · mejor en test: CatBoost 0,0246 |
| 40 · Permanencia | Random Survival Forest | C-index 0,683 con un jugador fuera | RF sin censura 0,647 · Cox 0,614 |

### Conclusiones

- **En los cuatro experimentos hay señal, pero modesta.**
  - El diseño de una sala permite anticipar algo de su riesgo y de su tiempo de permanencia. En ambos casos los modelos de árboles superan con claridad a los lineales.
  - Conocer qué enemigos hay en una sala, y no solo cuántos, mejora la estimación del riesgo.
- **Los dos clusterings llegan a la misma conclusión por caminos distintos.** Tanto las salas como los momentos de juego forman un continuo que K-means divide en zonas útiles, y en ninguno de los dos casos un algoritmo de densidad confirma los grupos. El de momentos es bastante más estable (0,95 frente a 0,61), previsiblemente porque trabaja con veinte veces más filas.
- **Lo que no ha funcionado:**
  - ni los tipos de sala ni los estilos son categorías naturales, y ambas particiones dependen de los jugadores con más datos;
  - la situación de partida predice el estilo solo a medias;
  - el modelo de riesgo elegido en validación no es el mejor en test;
  - tratar la censura mejora poco frente a ignorarla.

### Limitaciones

- **La muestra es pequeña y desigual:** seis jugadores, dos de los cuales aportan el 80 % de los datos, y apenas hay jugadores sin experiencia previa.
- **Hay muy pocas muertes:** 82 en 2.700 visitas, así que el test del modelo de riesgo solo contiene 17.
- **Todos los datos son de un solo juego.**
- **Las características de las salas salen de partidas observadas**, no de un catálogo de diseño disponible antes de jugar. La promesa de evaluar una sala antes de testearla está todavía por demostrar.
- **Los experimentos se cerraron sobre dos cortes de datos distintos**, así que sus cifras no se comparan entre sí.

### Siguientes pasos

1. **Más jugadores**, sobre todo novatos, hasta poder validar con varias decenas de perfiles.
2. **Variables de sala construidas a partir del diseño** y no de las partidas, que es lo que haría la herramienta utilizable antes del primer test.
3. **Combinar las herramientas.** Por ejemplo:
   - cruzar estilos de juego con tipos de sala;
   - estudiar cómo cambia el estilo a lo largo de la partida;
   - usar una tipología basada solo en diseño como entrada de los modelos de riesgo y permanencia;
   - incorporar los primeros segundos de cada visita al modelo de permanencia.
4. **Repetir los cuatro experimentos sobre un mismo corte** con la pipeline del repositorio.
