"""Experimento 40 · Tiempo de permanencia en sala (análisis de supervivencia).

Mismas transformaciones y modelos que `notebooks/40_permanencia_en_sala.ipynb` (Christian Rivera), extraídos a
funciones. Datos: `data/corte_A/dataset_S8_supervivencia_sala.csv` (una fila por visita, corte A).
Evento: salir por una puerta (`event_gate = 1`); censura: muerte, abandono o teletransporte.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

SEED = 42
ID_COLS = ["visit_id", "jugador", "session", "scene", "exit_reason"]
TIEMPO, EVENTO = "dur_game_s", "event_gate"
# Datos fijos del jugador: fuera, para que el modelo aprenda la sala y no quién juega
PLAYER_META = ["player_experience_h", "player_experience_h_missing", "player_achievements", "player_beat_game",
               "player_group", "main_device"]
MAPA_BINARIO = {"True": 1, "False": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}

# Candidatos comparados con Leave-One-Player-Out (secciones 4.1 y 4.2 del notebook)
CANDIDATOS = {
    "RF MLpedia (solo salidas por puerta)": lambda: RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=15, max_features="sqrt", random_state=SEED, n_jobs=-1),
    "Cox (alpha=0.1)": lambda: CoxPHSurvivalAnalysis(alpha=0.1),
    "RSF regularizado (depth=8, leaf=15)": lambda: RandomSurvivalForest(
        n_estimators=200, max_depth=8, min_samples_leaf=15, min_samples_split=30, max_features="sqrt",
        random_state=SEED, n_jobs=-1),
    "RSF sin regularizar (depth=None, leaf=3)": lambda: RandomSurvivalForest(
        n_estimators=150, max_depth=None, min_samples_leaf=3, max_features="sqrt", random_state=SEED, n_jobs=-1),
}
# Modelo final del notebook (sección 5.1): el RSF sin regularizar con 200 árboles, sobre todas las visitas
FINAL = dict(n_estimators=200, max_depth=None, min_samples_leaf=3, max_features="sqrt", random_state=SEED, n_jobs=-1)


def preparar(df, columnas=None):
    """Matriz X (variables observables al entrar en la sala) con `map_zone` en dummies.

    Con `columnas` (las del entrenamiento) alinea una tabla nueva: añade las que falten a 0 y quita las sobrantes.
    """
    df = df.copy()
    for col in ["room_has_boss", "room_has_bench"]:
        df[col] = df[col].astype(str).map(MAPA_BINARIO).fillna(0).astype(int)
    features = [c for c in df.columns if c not in ID_COLS + [TIEMPO, EVENTO] + PLAYER_META]
    X = pd.get_dummies(df[features], columns=["map_zone"], drop_first=columnas is None).astype(float)
    return X if columnas is None else X.reindex(columns=columnas, fill_value=0.0)


def respuesta(df):
    return Surv.from_arrays(event=df[EVENTO].astype(bool).values, time=df[TIEMPO].values)


def _riesgo(modelo, X_tr, y_tr, X_te):
    if isinstance(modelo, RandomForestRegressor):
        # Un regresor no entiende la censura: se entrena con las salidas por puerta y log(1 + t);
        # menos tiempo predicho = más riesgo de salir pronto.
        obs = y_tr["event"]
        modelo.fit(X_tr[obs], np.log1p(y_tr["time"][obs]))
        return -modelo.predict(X_te)
    return modelo.fit(X_tr, y_tr).predict(X_te)


def evaluar_lopo(X, y, grupos):
    """C-index de cada candidato dejando fuera un jugador cada vez."""
    filas = []
    for nombre, crear in CANDIDATOS.items():
        fila = {"modelo": nombre}
        for tr, te in LeaveOneGroupOut().split(X, y, grupos):
            riesgo = _riesgo(crear(), X.iloc[tr], y[tr], X.iloc[te])
            fila[grupos[te][0]] = concordance_index_censored(y[te]["event"], y[te]["time"], riesgo)[0]
        filas.append(fila)
    tabla = pd.DataFrame(filas).set_index("modelo")
    tabla["media_lopo"] = tabla.mean(axis=1)
    return tabla


def train(dataset_csv, models_dir, results_dir):
    """Compara los candidatos con LOPO, ajusta el modelo final y guarda modelo y métricas. Devuelve el resumen."""
    df = pd.read_csv(dataset_csv)
    X, y, grupos = preparar(df), respuesta(df), df["jugador"].values
    tabla = evaluar_lopo(X, y, grupos)
    final = RandomSurvivalForest(**FINAL).fit(X, y)

    metricas = {"visitas": len(df), "variables": X.shape[1], "censura": float(1 - df[EVENTO].mean()),
                "mejor_lopo": tabla["media_lopo"].idxmax(), "modelo_final": "RSF sin regularizar (200 árboles)",
                "c_index_lopo": tabla.round(4).reset_index().to_dict(orient="records")}
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": final, "columnas": list(X.columns)}, models_dir / "40_permanencia_en_sala.joblib")
    (results_dir / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    tabla.round(4).to_csv(results_dir / "c_index_lopo.csv")
    return metricas


def predict(modelo, visitas, t_ref=30.0):
    """Riesgo, tiempo mediano de salida y probabilidad de haber salido a los `t_ref` s para cada visita."""
    if not isinstance(modelo, dict):
        modelo = joblib.load(modelo)
    rsf = modelo["modelo"]
    X = preparar(visitas, columnas=modelo["columnas"])
    curvas = rsf.predict_survival_function(X)
    mediana = [fn.x[np.argmax(fn.y <= 0.5)] if (fn.y <= 0.5).any() else np.nan for fn in curvas]
    return visitas.assign(riesgo=rsf.predict(X), t_mediano_salida_s=mediana,
                          **{f"prob_salida_{int(t_ref)}s": [1.0 - fn(t_ref) for fn in curvas]})
