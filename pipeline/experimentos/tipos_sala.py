"""Experimento 20 · Tipos de sala (K-means sobre una fila por sala).

Mismas transformaciones y regla de elección de k que `notebooks/20_tipos_de_sala.ipynb` (Rodrigo Chemite),
extraídas a funciones. Datos: tablas limpias del corte A (`data/corte_A/hk_tablas_limpias/`).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MIN_VISITAS_SALA = 3          # una sala entra si tiene al menos 3 visitas válidas
K_RANGO = range(3, 10)        # valores de k candidatos
ESTABILIDAD_MIN = 0.55        # ARI bootstrap mínimo para aceptar un k
MIN_TAM_FRAC = 0.03           # ningún tipo con menos del 3 % de las salas…
MIN_TAM_ABS = 5               # …ni con menos de 5 salas
N_BOOT = 20                   # submuestras del 80 % para medir la estabilidad

COMPORT_VIS = ["mv_airborne_pct", "mv_wallSliding_pct", "mv_dashing_pct", "mv_attacking_pct", "mv_swimming_pct",
               "mv_onGround_pct", "rate_attack_per_s", "rate_kills_per_min", "rate_jump_per_s", "mv_speed_mean"]
CATALOGO = ["log_n_enemigos", "log_hp_enemigos", "jefe", "banco", "vecinos", "log_ancho", "log_alto", "pinchos", "acido"]
CL = (["med_" + c for c in COMPORT_VIS]
      + ["log_med_dur", "med_damage_taken", "death_rate", "hazard_respawn_rate", "bench_rest_rate"] + CATALOGO)

FIRMAS = {
    "Jefe / arena": ["jefe", "log_hp_enemigos", "death_rate", "med_damage_taken"],
    "Combate": ["med_rate_kills_per_min", "med_mv_attacking_pct", "log_n_enemigos", "med_rate_attack_per_s"],
    "Plataformeo con peligros": ["hazard_respawn_rate", "pinchos", "med_mv_wallSliding_pct", "med_mv_airborne_pct",
                                 "med_rate_jump_per_s"],
    "Plataformeo ligero": ["med_mv_airborne_pct", "med_rate_jump_per_s", "-log_n_enemigos", "-log_med_dur"],
    "Agua / ácido": ["med_mv_swimming_pct", "acido"],
    "Banco / descanso": ["banco", "bench_rest_rate"],
    "Hub / cruce": ["vecinos", "log_ancho"],
    "Tránsito rápido": ["-log_med_dur", "med_mv_speed_mean", "med_mv_onGround_pct"],
}


def a_num(s):
    """True/False (bool o texto) -> 1/0; el resto a número."""
    return pd.to_numeric(s.map(lambda x: 1.0 if x in (True, "True") else (0.0 if x in (False, "False") else x)),
                         errors="coerce")


def tabla_salas(tablas_dir, jugadores_fuera=()):
    """Una fila por sala (≥ MIN_VISITAS_SALA visitas válidas) con las 24 variables CL."""
    tablas_dir = Path(tablas_dir)
    visitas = pd.read_csv(tablas_dir / "visits.csv", low_memory=False)
    catalogo = pd.read_csv(tablas_dir / "salas_catalogo.csv")
    rooms = pd.read_csv(tablas_dir / "rooms.csv", low_memory=False)
    vis = visitas[a_num(visitas["valid"]) == 1].copy()
    vis = vis[~vis["jugador"].isin(jugadores_fuera)]

    C_ = catalogo.set_index("scene")
    catal = pd.DataFrame(index=C_.index)
    catal["log_n_enemigos"] = np.log1p(C_["n_enemigos"].fillna(0))
    catal["log_hp_enemigos"] = np.log1p(C_["hp_enemigos_total"].fillna(0))
    catal["jefe"] = a_num(C_["is_boss_scene"])
    catal["banco"] = a_num(rooms.set_index("scene")["has_bench"]).reindex(C_.index)
    catal["vecinos"] = C_["n_vecinos"]
    catal["log_ancho"] = np.log1p(C_["hero_span_w"].clip(lower=0))
    catal["log_alto"] = np.log1p(C_["hero_span_h"].clip(lower=0))
    catal["pinchos"], catal["acido"] = a_num(C_["has_spikes"]), a_num(C_["has_acid"])

    for c in COMPORT_VIS + ["dur_game_s", "damage_taken", "hazard_respawns", "bench_rests"]:
        vis[c] = pd.to_numeric(vis[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    vis["died"] = a_num(vis["died"])

    g = vis.groupby("scene")
    R = pd.DataFrame({"n_visitas": g.size()})
    for c in COMPORT_VIS:
        R["med_" + c] = g[c].median()
    R["med_dur_game_s"] = g["dur_game_s"].median()
    R["log_med_dur"] = np.log1p(R["med_dur_game_s"])
    R["med_damage_taken"] = g["damage_taken"].median()
    R["death_rate"] = g["died"].mean()
    R["hazard_respawn_rate"] = g["hazard_respawns"].mean()
    R["bench_rest_rate"] = g["bench_rests"].mean()
    R = R[R["n_visitas"] >= MIN_VISITAS_SALA]
    R = R.reindex([sc for sc in rooms["scene"] if sc in R.index])   # mismo orden que el notebook (orden de rooms.csv)
    return R.join(catal, how="left")


def preprocesador():
    """Imputación por mediana y estandarización (z-score) de las 24 variables."""
    return Pipeline([("imputar", SimpleImputer(strategy="median")), ("z", StandardScaler())])


def evaluar_k(Z, seed=SEED):
    """Métricas de K-means para k = 2…9 y estabilidad bootstrap para los k candidatos (como el notebook)."""
    Z = np.asarray(Z)
    rng = np.random.default_rng(seed)
    filas = []
    for k in range(2, 10):
        full = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        fila = {"k": k, "silueta": silhouette_score(Z, full.labels_),
                "calinski_harabasz": calinski_harabasz_score(Z, full.labels_),
                "davies_bouldin": davies_bouldin_score(Z, full.labels_),
                "tipo_menor": int(np.bincount(full.labels_).min()), "estabilidad": np.nan}
        if k in K_RANGO:
            aris = []
            for b in range(N_BOOT):
                idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
                aris.append(adjusted_rand_score(full.labels_[idx],
                                                KMeans(n_clusters=k, n_init=10, random_state=b).fit(Z[idx]).labels_))
            fila["estabilidad"] = float(np.mean(aris))
        filas.append(fila)
    return pd.DataFrame(filas).set_index("k")


def elegir_k(tabla, n_salas):
    """Mayor k candidato con estabilidad ≥ ESTABILIDAD_MIN y sin tipos demasiado pequeños."""
    min_tam = max(MIN_TAM_ABS, int(np.ceil(MIN_TAM_FRAC * n_salas)))
    t = tabla.loc[list(K_RANGO)]
    validos = t[(t["estabilidad"] >= ESTABILIDAD_MIN) & (t["tipo_menor"] >= min_tam)]
    return int(validos.index.max()) if len(validos) else int(t["estabilidad"].idxmax())


def nombrar(perfil):
    """Nombre de cada tipo a partir de su centroide estandarizado (puntuación > 0,3; si no, 'Mixta n')."""
    def puntos(fila, firma):
        return np.mean([-fila[c[1:]] if c.startswith("-") else fila[c] for c in firma])
    pts = pd.DataFrame({n: perfil.apply(lambda f: puntos(f, firma), axis=1) for n, firma in FIRMAS.items()})
    nombres = {}
    for (cl, n), s in pts.stack().sort_values(ascending=False).items():
        if s > 0.3 and cl not in nombres and n not in nombres.values():
            nombres[cl] = n
    for i, cl in enumerate([c for c in perfil.index if c not in nombres], 1):
        nombres[cl] = f"Mixta {i}"
    return {int(c): n for c, n in nombres.items()}


def train(tablas_dir, models_dir, results_dir, k=None):
    """Ajusta los tipos de sala y guarda modelo, métricas y la asignación de cada sala. Devuelve el resumen."""
    R = tabla_salas(tablas_dir)
    prep = preprocesador().fit(R[CL].astype(float))
    Z = prep.transform(R[CL].astype(float))
    tabla_k = evaluar_k(Z)
    k = k or elegir_k(tabla_k, len(R))
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=SEED).fit(Z)
    nombres = nombrar(pd.DataFrame(km.cluster_centers_, columns=CL))

    # Robustez: sin cada jugador (rehaciendo la tabla de salas) y comparando las salas comunes
    visitas = pd.read_csv(Path(tablas_dir) / "visits.csv", usecols=["jugador"])
    lopo = {}
    base = pd.Series(km.labels_, index=R.index)
    for jug in sorted(visitas["jugador"].dropna().unique()):
        R_j = tabla_salas(tablas_dir, jugadores_fuera=[jug])
        lab_j = pd.Series(KMeans(n_clusters=k, n_init=20, random_state=SEED)
                          .fit(preprocesador().fit_transform(R_j[CL].astype(float))).labels_, index=R_j.index)
        comunes = R.index.intersection(R_j.index)
        lopo[jug] = float(adjusted_rand_score(base[comunes], lab_j[comunes]))

    salas = R.assign(tipo_sala=pd.Series(km.labels_, index=R.index).map(nombres))
    metricas = {"salas": len(R), "variables": len(CL), "k": k, "silueta": float(silhouette_score(Z, km.labels_)),
                "estabilidad": float(tabla_k.loc[k, "estabilidad"]),
                "tamanos": salas["tipo_sala"].value_counts().to_dict(), "ari_sin_jugador": lopo,
                "seleccion_k": tabla_k.round(4).reset_index().to_dict(orient="records")}

    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"prep": prep, "kmeans": km, "nombres": nombres, "variables": CL}, models_dir / "20_tipos_de_sala.joblib")
    (results_dir / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    salas[["n_visitas", "tipo_sala"]].to_csv(results_dir / "tipo_por_sala.csv")
    return metricas


def predict(modelo, salas):
    """Asigna un tipo a cada sala (una fila por sala con las columnas CL). `modelo`: dict de `train` o su ruta."""
    if not isinstance(modelo, dict):
        modelo = joblib.load(modelo)
    grupo = modelo["kmeans"].predict(modelo["prep"].transform(salas[modelo["variables"]].astype(float)))
    return salas.assign(grupo=grupo, tipo_sala=pd.Series(grupo, index=salas.index).map(modelo["nombres"]))
