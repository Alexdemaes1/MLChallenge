"""Rutas y constantes comunes de la pipeline."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("HK_DATA_DIR", RAIZ / "data"))
PROCESSED = DATA / "processed"      # salida de la ETL (corte B)
CORTE_A = DATA / "corte_A"          # tablas congeladas del corte A (experimentos 20, 30 y 40)
TABLAS = DATA / "tablas"            # tablas intermedias que construye la pipeline
MODELS = RAIZ / "models"
RESULTS = RAIZ / "results"

SEED = 42
