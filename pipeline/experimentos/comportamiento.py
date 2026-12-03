"""Experimento 10 · Patrones de comportamiento del jugador según la situación.

Unidad de análisis: una ventana de 10 s de juego activo dentro de una visita a una sala.
Mismas transformaciones que `notebooks/10_comportamiento.ipynb`, extraídas a funciones.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

VENTANA_S = 10.0             # duración de la ventana, en segundos de juego activo
MIN_ACTIVO_S = 9.5           # la última ventana de una visita, si queda corta, se descarta
DT_MAX = 0.1                 # un hueco mayor entre muestras no cuenta como juego activo
HORIZONTE_MUERTE_S = 10.0    # "muere poco después": dentro de la ventana o en los 10 s siguientes

# `cstate` llega como float64 en data/processed (las filas sin héroe lo dejan vacío) y por encima de 2**53
# pierde los bits 0 y 1; solo se usan bits altos. "En el aire" sale de `hero_state` (3 = airborne).
BIT_ATACANDO = 16                     # docs/schema.md del mod, apartado 5.1
HERO_AIRBORNE = 3
# Estados del FSM `Spell Control` en los que empieza un hechizo (vengeful spirit, desolate dive, howling wraiths)
INICIO_HECHIZO = {"Fireball Antic", "Quake Antic", "Scream Antic1", "Scream Antic2", "SG Antic"}
# Golpes dados por el jugador (fuera: ácido, agua de la ciudad, explosiones del entorno)
ATAQUES_JUGADOR = {"Nail", "Spell", "NailBeam", "SharpShadow"}

# Variables de estilo que entran en el clustering (solo acciones). `pct_atacando` se calcula pero no entra:
# correlación 0,90 con `ataques_s`. Las tasas, muy asimétricas, pasan por log1p antes de estandarizar.
ESTILO = ["ataques_s", "dashes_s", "saltos_s", "hechizos_s", "focus_s", "pct_aire", "velocidad", "golpes_s"]
ESTILO_LOG = ["ataques_s", "dashes_s", "saltos_s", "hechizos_s", "focus_s", "golpes_s"]
MIN_ENEMIGOS = 1             # situación de combate: al menos un enemigo vivo en la sala al empezar la ventana
SITUACION = ["vida_ini", "alma_ini", "enemigos_vivos"]
COSTE = ["danio", "golpes_recibidos", "muerte_10s"]

_FRAMES = ["seq", "t_game", "scene", "gs", "vx", "vy", "hp", "hp_max", "blue", "soul",
           "cstate", "hero_state", "accepting", "gap"]


def _bit(cstate, bit):
    valores = cstate.fillna(0).to_numpy(dtype="int64")
    return pd.Series(((valores >> bit) & 1).astype(bool), index=cstate.index)


def _col(df, nombre, defecto=np.nan):
    return df[nombre] if nombre in df.columns else pd.Series(defecto, index=df.index)


def ventanas_sesion(ses_dir):
    """Tabla de ventanas de una sesión procesada (`data/processed/sessions/<session_id>/`)."""
    ses_dir = Path(ses_dir)
    fr = pd.read_parquet(ses_dir / "frames.parquet", columns=_FRAMES)
    fr = fr.sort_values("seq", kind="stable").reset_index(drop=True)

    # Visita: tramo continuo de muestras en la misma sala.
    fr["visita"] = (fr["scene"] != fr["scene"].shift()).cumsum()
    activo = (fr["gs"] == 4) & (fr["accepting"] == 1) & (fr["gap"].fillna(0) == 0)
    dt = (fr["t_game"].shift(-1) - fr["t_game"]).fillna(0)
    dt = dt.where(dt.between(0, DT_MAX) & (fr["visita"].shift(-1) == fr["visita"]), 0.0)
    fr["dt"] = np.where(activo, dt, 0.0)
    fr["t_activo"] = fr.groupby("visita")["dt"].cumsum() - fr["dt"]
    fr["ventana"] = (fr["t_activo"] // VENTANA_S).astype(int)

    # Estilo desde frames: proporciones de tiempo, velocidad y arranques de hechizo y focus.
    fr["aire"] = (fr["hero_state"] == HERO_AIRBORNE) * fr["dt"]
    fr["atacando"] = _bit(fr["cstate"], BIT_ATACANDO) * fr["dt"]
    fr["vel"] = np.hypot(fr["vx"].fillna(0), fr["vy"].fillna(0)) * fr["dt"]

    clave = ["visita", "ventana"]
    act = fr[activo]
    g = act.groupby(clave)
    v = pd.DataFrame({
        "scene": g["scene"].first(),
        "t_ini": g["t_game"].first(),
        "t_fin": g["t_game"].last(),
        "activo_s": g["dt"].sum(),
        "pct_aire": g["aire"].sum(),
        "pct_atacando": g["atacando"].sum(),
        "velocidad": g["vel"].sum(),
        "vida_ini": g["hp"].first() / g["hp_max"].first(),
        "hp_ini": g["hp"].first(),
        "hp_max": g["hp_max"].first(),
        "alma_ini": g["soul"].first() / 99,
    })
    for c in ["pct_aire", "pct_atacando", "velocidad"]:
        v[c] = v[c] / v["activo_s"]

    # Muestra de referencia para situar pulsaciones y eventos en su visita y ventana.
    ref = fr[["t_game", "scene", "visita", "ventana"]].astype({"t_game": float})

    inicio_visita = fr.groupby("visita")["t_game"].first().astype(float)

    def situar(df, por_sala):
        df = df.dropna(subset=["t_game"]).astype({"t_game": float}).sort_values("t_game")
        if df.empty:
            return df.assign(visita=pd.Series(dtype=int), ventana=pd.Series(dtype=int))
        kw = dict(on="t_game", direction="nearest" if por_sala else "backward")
        if por_sala:
            kw["by"] = "scene"
        r = ref.sort_values("t_game")
        return pd.merge_asof(df, r if por_sala else r.drop(columns="scene"), **kw).dropna(subset=["visita"])

    # Pulsaciones (solo con el héroe aceptando input).
    inp = pd.read_parquet(ses_dir / "inputs.parquet", columns=["t_game", "action", "ev", "accepting"])
    inp = situar(inp[(inp["ev"] == "down") & (inp["accepting"] == 1)], por_sala=False)
    pulsaciones = inp.pivot_table(index=clave, columns="action", values="t_game", aggfunc="size", fill_value=0)
    for accion, col in [("attack", "ataques"), ("dash", "dashes"), ("jump", "saltos")]:
        v[col] = pulsaciones[accion].reindex(v.index).fillna(0) if accion in pulsaciones else 0

    # Eventos: golpes dados y recibidos, hechizos, focus, muertes y enemigos vivos.
    ev = pd.read_parquet(ses_dir / "events.parquet").sort_values("seq", kind="stable")
    # Los enemy_spawn de los enemigos presentes al entrar se escriben entre scene_exit y scene_enter, con el
    # nombre de la sala anterior: se asignan a la visita que empieza a continuación.
    frontera = ev["type"].where(ev["type"].isin(["scene_exit", "scene_enter"])).ffill()
    entrada = (ev["type"] == "enemy_spawn") & (frontera != "scene_enter")
    ev_entrada = ev[entrada].astype({"t_game": float}).sort_values("t_game")
    starts = inicio_visita.rename("t_inicio").reset_index().sort_values("t_inicio")
    ev_entrada = pd.merge_asof(ev_entrada, starts, left_on="t_game", right_on="t_inicio",
                               direction="forward", tolerance=5.0).dropna(subset=["visita"])
    ev_entrada["ventana"] = 0
    ev = pd.concat([situar(ev[~entrada], por_sala=True), ev_entrada.drop(columns="t_inicio")], ignore_index=True)
    tipo = ev["type"]
    golpes = ev[(tipo == "hit_dealt") & (_col(ev, "p.kind") == "hit")
                & _col(ev, "p.attack_type").isin(ATAQUES_JUGADOR)].groupby(clave).size()
    v["hechizo"] = (ev[(tipo == "fsm_state") & (_col(ev, "p.fsm") == "Spell Control")
                       & _col(ev, "p.to").isin(INICIO_HECHIZO)].groupby(clave).size().reindex(v.index).fillna(0))
    v["focus"] = ev[(tipo == "focus") & (_col(ev, "p.phase") == "start")].groupby(clave).size().reindex(v.index).fillna(0)
    rec = ev[tipo == "hit_taken"].copy()
    rec["danio"] = ((_col(rec, "p.hp_before") - _col(rec, "p.hp_after")).fillna(0)
                    + (_col(rec, "p.blue_before") - _col(rec, "p.blue_after")).fillna(0)).clip(lower=0)
    v["golpes"] = golpes.reindex(v.index).fillna(0)
    v["golpes_recibidos"] = rec.groupby(clave).size().reindex(v.index).fillna(0)
    v["danio"] = rec.groupby(clave)["danio"].sum().reindex(v.index).fillna(0)

    muertes = ev.loc[tipo == "death", "t_game"].to_numpy()
    fin = v["t_fin"].to_numpy()
    ini = v["t_ini"].to_numpy()
    v["muerte_10s"] = [bool(((muertes >= a) & (muertes <= b + HORIZONTE_MUERTE_S)).any()) for a, b in zip(ini, fin)]

    v["enemigos_vivos"] = _enemigos_vivos(ev, v)

    v = v[v["activo_s"] >= MIN_ACTIVO_S].copy()
    tasas = {"ataques": "ataques_s", "dashes": "dashes_s", "saltos": "saltos_s",
             "hechizo": "hechizos_s", "focus": "focus_s", "golpes": "golpes_s"}
    for col, tasa in tasas.items():
        v[tasa] = v[col] / v["activo_s"]

    session_id = ses_dir.name
    v = v.reset_index()
    v.insert(0, "session_id", session_id)
    v.insert(0, "player", session_id.split("_")[0])
    v.insert(2, "visit_id", [f"{session_id}_v{n:04d}" for n in v["visita"]])
    return v


def _enemigos_vivos(ev, v):
    """Enemigos aparecidos y aún no muertos en la sala al empezar cada ventana (por `iid`)."""
    iid = "p.enemy.iid"
    if iid not in ev.columns:
        return 0
    vivos_ini = pd.Series(0, index=v.index, dtype=float)
    aparece = ev[(ev["type"] == "enemy_spawn") & (_col(ev, "p.already_dead") != True)]  # noqa: E712
    muere = ev[ev["type"] == "enemy_killed"]
    aparece = aparece.sort_values("t_game").drop_duplicates(["visita", iid])
    muere = muere.sort_values("t_game").drop_duplicates(["visita", iid])
    for visita, idx in v.groupby(level="visita").groups.items():
        t0 = v.loc[idx, "t_ini"].to_numpy()
        ta = np.sort(aparece.loc[aparece["visita"] == visita, "t_game"].to_numpy())
        tm = np.sort(muere.loc[muere["visita"] == visita, "t_game"].to_numpy())
        vivos_ini.loc[idx] = np.searchsorted(ta, t0, side="right") - np.searchsorted(tm, t0, side="right")
    return vivos_ini.clip(lower=0)


def construir_ventanas(proc_dir, sesiones=None):
    """Ventanas de todas las sesiones válidas de `data/processed/` (o de las indicadas)."""
    proc_dir = Path(proc_dir)
    dirs = sorted(d for d in (proc_dir / "sessions").iterdir() if d.is_dir())
    if sesiones is not None:
        dirs = [d for d in dirs if d.name in set(sesiones)]
    tabla = pd.concat([ventanas_sesion(d) for d in dirs], ignore_index=True)
    zonas = _zona_por_sala(proc_dir)
    if zonas is not None:
        tabla.insert(tabla.columns.get_loc("scene") + 1, "map_zone", tabla["scene"].map(zonas))
    return tabla


def _zona_por_sala(proc_dir):
    f = Path(proc_dir) / "events.parquet"
    if not f.exists():
        return None
    ev = pd.read_parquet(f, columns=["type", "scene", "p.map_zone"])
    ent = ev[ev["type"] == "scene_enter"].dropna(subset=["p.map_zone"])
    return ent.groupby("scene")["p.map_zone"].agg(lambda s: s.mode().iat[0])


# ----------------------------------------------------------------------------------------------
# Modelo: K-means sobre las variables de estilo (log1p + z-score), k elegido por silueta y estabilidad
# ----------------------------------------------------------------------------------------------
K_RANGO = range(2, 9)
ESTABILIDAD_MIN = 0.80       # ARI medio mínimo en submuestras del 80 % para aceptar un k
N_BOOT = 20
SEED = 42

# Nombre de cada estilo: se compara el centroide (en desviaciones típicas) con estas firmas;
# cada nombre se usa una vez, empezando por la pareja grupo-firma con más puntuación.
FIRMAS = {
    "Curación (focus)": ["focus_s"],
    "Hechizos": ["hechizos_s"],
    "Agresivo": ["ataques_s", "golpes_s"],
    "Móvil / esquiva": ["pct_aire", "velocidad", "saltos_s", "dashes_s"],
    "Pasivo": ["-velocidad", "-ataques_s", "-saltos_s", "-dashes_s"],
}


def combate(ventanas):
    """Ventanas en situación de combate (al menos un enemigo vivo al empezar)."""
    return ventanas[ventanas["enemigos_vivos"] >= MIN_ENEMIGOS].reset_index(drop=True)


def preprocesador():
    resto = [c for c in ESTILO if c not in ESTILO_LOG]
    return Pipeline([
        ("log", ColumnTransformer([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ESTILO_LOG),
                                   ("resto", "passthrough", resto)], verbose_feature_names_out=False)),
        ("z", StandardScaler()),
    ]).set_output(transform="pandas")


def evaluar_k(Z, k_rango=K_RANGO, n_boot=N_BOOT, seed=SEED):
    """Silueta, Davies-Bouldin y estabilidad bootstrap (ARI) de K-means para cada k."""
    Z = np.asarray(Z)
    rng = np.random.default_rng(seed)
    filas = []
    for k in k_rango:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        aris = []
        for b in range(n_boot):
            idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
            aris.append(adjusted_rand_score(km.labels_[idx], KMeans(n_clusters=k, n_init=10, random_state=b).fit(Z[idx]).labels_))
        filas.append({"k": k, "silueta": silhouette_score(Z, km.labels_), "davies_bouldin": davies_bouldin_score(Z, km.labels_),
                      "estabilidad": float(np.mean(aris)), "grupo_menor": int(np.bincount(km.labels_).min())})
    return pd.DataFrame(filas).set_index("k")


def elegir_k(tabla):
    """Mayor silueta entre los k con estabilidad >= ESTABILIDAD_MIN (si no hay, el más estable)."""
    validos = tabla[tabla["estabilidad"] >= ESTABILIDAD_MIN]
    return int(validos["silueta"].idxmax()) if len(validos) else int(tabla["estabilidad"].idxmax())


def nombrar(centroides):
    """Nombre de cada grupo a partir de su centroide estandarizado (DataFrame grupos x ESTILO)."""
    def puntos(fila, firma):
        return np.mean([-fila[c[1:]] if c.startswith("-") else fila[c] for c in firma])
    pts = pd.DataFrame({n: centroides.apply(lambda f: puntos(f, firma), axis=1) for n, firma in FIRMAS.items()})
    nombres = {}
    for (grupo, nombre), _ in pts.stack().sort_values(ascending=False).items():
        if grupo not in nombres and nombre not in nombres.values():
            nombres[grupo] = nombre
    for i, g in enumerate([g for g in centroides.index if g not in nombres], 1):
        nombres[g] = f"Mixto {i}"
    return {int(g): n for g, n in nombres.items()}


def train(ventanas, models_dir, results_dir, k=None):
    """Ajusta el modelo de estilos y guarda modelo, métricas y perfiles. Devuelve el resumen."""
    datos = combate(ventanas)
    prep = preprocesador().fit(datos[ESTILO])
    Z = prep.transform(datos[ESTILO])
    tabla_k = evaluar_k(Z)
    k = k or elegir_k(tabla_k)
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
    nombres = nombrar(pd.DataFrame(km.cluster_centers_, columns=Z.columns))
    modelo = {"prep": prep, "kmeans": km, "nombres": nombres, "variables": ESTILO}

    datos = datos.assign(estilo=pd.Series(km.labels_).map(nombres))
    perfil = datos.groupby("estilo")[ESTILO + SITUACION + COSTE].mean().assign(ventanas=datos["estilo"].value_counts())
    lopo = {}
    for jugador in sorted(datos["player"].unique()):
        fuera = (datos["player"] != jugador).to_numpy()
        km_j = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z[fuera])
        lopo[jugador] = float(adjusted_rand_score(km.labels_, km_j.predict(Z)))
    metricas = {"ventanas": len(datos), "k": k, "silueta": float(tabla_k.loc[k, "silueta"]),
                "estabilidad": float(tabla_k.loc[k, "estabilidad"]), "ari_sin_jugador": lopo,
                "seleccion_k": tabla_k.round(4).reset_index().to_dict(orient="records")}

    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, models_dir / "10_comportamiento.joblib")
    (results_dir / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    perfil.round(4).to_csv(results_dir / "perfil_estilos.csv")
    return metricas


def predict(modelo, ventanas):
    """Asigna un estilo a cada ventana. `modelo` es el dict guardado por `train` (o su ruta)."""
    if not isinstance(modelo, dict):
        modelo = joblib.load(modelo)
    Z = modelo["prep"].transform(ventanas[modelo["variables"]])
    grupo = modelo["kmeans"].predict(Z)
    return ventanas.assign(grupo=grupo, estilo=pd.Series(grupo, index=ventanas.index).map(modelo["nombres"]))
