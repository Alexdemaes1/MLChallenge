"""Pipeline de HKTelemetry: el análisis de los notebooks como proceso estándar.

Uso: python -m pipeline.cli {download|build|train|predict} ...

  build                      construye las tablas de los experimentos desde data/processed/
  train 10                   entrena el modelo del experimento y guarda modelo y métricas
  predict 10 [--entrada T]   asigna estilo a una tabla de ventanas con el modelo guardado
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from pipeline import config

EXPERIMENTOS = ["10", "20", "30", "40"]
PENDIENTES = {"20", "30", "40"}   # dependen de las tablas del corte A, todavía no incorporadas
TABLA_10 = config.TABLAS / "ventanas_10.parquet"


def _leer(ruta):
    ruta = Path(ruta)
    return pd.read_parquet(ruta) if ruta.suffix == ".parquet" else pd.read_csv(ruta)


def build(args):
    from pipeline.experimentos import comportamiento
    if not (config.PROCESSED / "sessions").is_dir():
        raise SystemExit(f"No encuentro {config.PROCESSED / 'sessions'}: descarga los datos o ejecuta la ETL.")
    config.TABLAS.mkdir(parents=True, exist_ok=True)
    ventanas = comportamiento.construir_ventanas(config.PROCESSED)
    ventanas.to_parquet(TABLA_10, index=False)
    print(f"[10] {len(ventanas):,} ventanas de {ventanas['session_id'].nunique()} sesiones -> {TABLA_10}")


def train(args):
    if args.experimento in PENDIENTES:
        raise SystemExit(f"El experimento {args.experimento} todavía no está en la pipeline (faltan las tablas del corte A).")
    from pipeline.experimentos import comportamiento
    if not TABLA_10.exists():
        build(args)
    metricas = comportamiento.train(_leer(TABLA_10), config.MODELS, config.RESULTS / "10_comportamiento", k=args.k)
    print(f"[10] {metricas['ventanas']:,} ventanas de combate · k = {metricas['k']} · "
          f"silueta {metricas['silueta']:.3f} · estabilidad {metricas['estabilidad']:.2f}")
    print(f"     modelo -> {config.MODELS / '10_comportamiento.joblib'} · métricas -> {config.RESULTS / '10_comportamiento'}")


def predict(args):
    if args.experimento in PENDIENTES:
        raise SystemExit(f"El experimento {args.experimento} todavía no está en la pipeline (faltan las tablas del corte A).")
    from pipeline.experimentos import comportamiento
    modelo = config.MODELS / "10_comportamiento.joblib"
    if not modelo.exists():
        raise SystemExit("No hay modelo guardado: ejecuta antes `python -m pipeline.cli train 10`.")
    entrada = Path(args.entrada) if args.entrada else TABLA_10
    salida = Path(args.salida) if args.salida else config.RESULTS / "10_comportamiento" / "predicciones.csv"
    ventanas = _leer(entrada)
    if not args.todas:
        ventanas = comportamiento.combate(ventanas)
    pred = comportamiento.predict(modelo, ventanas)
    salida.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(salida, index=False)
    print(f"[10] {len(pred):,} ventanas -> {salida}")
    print(pred["estilo"].value_counts().to_string())


def main(argv=None):
    for flujo in (sys.stdout, sys.stderr):        # tildes legibles también al redirigir la salida en Windows
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="pipeline", description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="orden", required=True)
    sub.add_parser("download", help="descarga los datos procesados publicados")
    sub.add_parser("build", help="construye las tablas de cada experimento desde data/processed/")
    p = sub.add_parser("train", help="entrena el modelo de un experimento")
    p.add_argument("experimento", choices=EXPERIMENTOS)
    p.add_argument("--k", type=int, default=None, help="[10] fija el número de estilos (por defecto, la regla del notebook)")
    p = sub.add_parser("predict", help="predice con un modelo guardado sobre una tabla")
    p.add_argument("experimento", choices=EXPERIMENTOS)
    p.add_argument("--entrada", help="tabla .parquet o .csv (por defecto, la que deja build)")
    p.add_argument("--salida", help="csv de salida (por defecto, en results/)")
    p.add_argument("--todas", action="store_true", help="[10] predice también las ventanas sin enemigos vivos")
    args = parser.parse_args(argv)

    if args.orden == "download":
        raise SystemExit("La descarga se activará cuando se publique la release de datos. "
                         "Mientras tanto, coloca data/processed/ como indica data/README.md.")
    {"build": build, "train": train, "predict": predict}[args.orden](args)


if __name__ == "__main__":
    main()
