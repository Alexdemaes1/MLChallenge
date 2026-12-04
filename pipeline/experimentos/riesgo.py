"""Experimento 30 · Riesgo de muerte por sala (regresión de la tasa de muerte).

Mismas transformaciones que `notebooks/30_riesgo_de_muerte.ipynb` (Carles Gozalbes), extraídas a funciones, sin
AutoGluon. Datos del corte A: el catálogo de salas y enemigos `data/corte_A/salas_hktelemetry/` y las visitas
`data/corte_A/hk_tablas_ligeras/visits.csv`. Una fila por sala jugable; objetivo: proporción de visitas válidas que
terminan en muerte, con el número de visitas como peso.

El modelo es el que el informe da como resultado del experimento: XGBoost con objetivo logístico, con los recuentos
por tipo de enemigo y los hiperparámetros que elige la búsqueda de la sección 4.3 del notebook. Se ajusta con las
salas de entrenamiento y se evalúa en el 20 % de salas reservado, como en el notebook.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

SEED = 42
NUMERICAS = ["n_enemies", "n_enemy_types", "enemy_hp_total", "enemy_hp_max"]
CATEGORICAS = ["map_zone"]
# Hiperparámetros elegidos por validación cruzada con tipos de enemigo (sección 4.3 del notebook)
PARAMETROS = dict(n_estimators=160, learning_rate=0.1, max_depth=3, min_child_weight=1, reg_lambda=1.0,
                  colsample_bytree=1.0)


def _indicador(serie):
    valores = serie.astype("string").str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if valores.isna().any():
        raise ValueError(f"Hay valores de {serie.name} que no se pueden interpretar.")
    return valores.astype(bool)


def tabla_salas(catalogo_dir, visitas_csv):
    """Una fila por sala jugable: zona, enemigos, recuento por tipo de enemigo y etiqueta (visitas, muertes, tasa)."""
    catalogo_dir = Path(catalogo_dir)
    rooms = pd.read_csv(catalogo_dir / "rooms.csv", keep_default_na=False).set_index("scene", verify_integrity=True)
    enemigos = pd.read_csv(catalogo_dir / "room_enemies.csv", keep_default_na=False)
    visitas = pd.read_csv(visitas_csv, usecols=["visit_id", "scene", "valid", "died"])

    salas = rooms.loc[rooms["scene_type"].eq("GAMEPLAY"), ["map_zone", *NUMERICAS]].copy()
    recuentos = pd.crosstab(enemigos["scene"], enemigos["type"]).reindex(salas.index, fill_value=0)
    salas = salas.join(recuentos.loc[:, recuentos.sum() > 0].add_prefix("n_tipo_"), validate="one_to_one")

    validas = visitas.loc[_indicador(visitas["valid"])].copy()
    validas["died"] = _indicador(validas["died"])
    etiquetas = validas.groupby("scene")["died"].agg(visitas="size", muertes="sum")
    salas = salas.join(etiquetas, validate="one_to_one").sort_index()
    salas["tasa_muerte"] = salas["muertes"] / salas["visitas"]
    return salas


def columnas(salas):
    """Predictores: las cinco características de diseño y el recuento de cada tipo de enemigo."""
    return NUMERICAS + [c for c in salas.columns if c.startswith("n_tipo_")] + CATEGORICAS


def modelo(numericas):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numericas),
        ("zona", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAS),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    xgb = XGBRegressor(booster="gbtree", objective="reg:logistic", tree_method="hist", random_state=SEED, n_jobs=1,
                       verbosity=0, **PARAMETROS)
    return Pipeline([("prep", prep), ("modelo", xgb)])


def brier_visita(tasa, p, visitas):
    """Brier por visita: en una sala con tasa r y predicción p, cada visita aporta r(1-p)² + (1-r)p²."""
    return float(np.average(tasa * (1 - p) ** 2 + (1 - tasa) * p ** 2, weights=visitas))


def train(catalogo_dir, visitas_csv, models_dir, results_dir):
    """Separa las salas como el notebook, ajusta el modelo, lo evalúa en CV y en test y guarda modelo y métricas."""
    salas = tabla_salas(catalogo_dir, visitas_csv)
    df = salas.loc[salas["visitas"].gt(0)].dropna(subset=["tasa_muerte"])
    cols = columnas(df)
    numericas = [c for c in cols if c not in CATEGORICAS]
    X, y, w = df[cols], df["tasa_muerte"].astype(float), df["visitas"].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=df["muertes"].gt(0))
    w_tr, w_te = w.loc[y_tr.index], w.loc[y_te.index]

    # Validación cruzada: las mismas cuatro particiones estratificadas del notebook, sobre las salas de entrenamiento
    cv = []
    for a, b in StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED).split(X_tr, y_tr.gt(0)):
        m = modelo(numericas).fit(X_tr.iloc[a], y_tr.iloc[a], modelo__sample_weight=w_tr.iloc[a])
        cv.append(brier_visita(y_tr.iloc[b], np.clip(m.predict(X_tr.iloc[b]), 0, 1), w_tr.iloc[b]))

    final = modelo(numericas).fit(X_tr, y_tr, modelo__sample_weight=w_tr)
    p = np.clip(final.predict(X_te), 0, 1)
    ref = DummyRegressor(strategy="mean").fit(X_tr, y_tr, sample_weight=w_tr).predict(X_te)

    metricas = {
        "salas": len(df), "visitas": int(w.sum()), "muertes": int(df["muertes"].sum()), "variables": len(cols),
        "tipos_de_enemigo": len(cols) - len(NUMERICAS) - len(CATEGORICAS),
        "train": {"salas": len(y_tr), "visitas": int(w_tr.sum())},
        "test": {"salas": len(y_te), "visitas": int(w_te.sum()), "muertes": int(round((y_te * w_te).sum()))},
        "modelo": "XGBoost logístico con tipos de enemigo", "hiperparametros": PARAMETROS,
        "brier_cv": round(float(np.mean(cv)), 6),
        "brier_test": round(brier_visita(y_te, p, w_te), 5),
        "mae_test_pp": round(100 * float(np.mean(np.abs(y_te - p))), 5),
        "referencia_global": {"brier_test": round(brier_visita(y_te, ref, w_te), 5),
                              "mae_test_pp": round(100 * float(np.mean(np.abs(y_te - ref))), 5)},
    }
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": final, "columnas": cols}, models_dir / "30_riesgo_de_muerte.joblib")
    (results_dir / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    return metricas


def predict(modelo, salas):
    """Probabilidad de morir en una visita a cada sala. Las columnas de tipos de enemigo que falten cuentan como 0."""
    if not isinstance(modelo, dict):
        modelo = joblib.load(modelo)
    faltan = [c for c in NUMERICAS + CATEGORICAS if c not in salas.columns]
    if faltan:
        raise SystemExit(f"A la tabla de entrada le faltan columnas: {', '.join(faltan)}.")
    X = salas.reindex(columns=modelo["columnas"]).fillna({c: 0 for c in modelo["columnas"] if c.startswith("n_tipo_")})
    return salas.assign(prob_muerte=np.clip(modelo["modelo"].predict(X), 0, 1))
