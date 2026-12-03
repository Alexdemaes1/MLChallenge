"""Pipeline de HKTelemetry: el análisis de los notebooks como proceso estándar.

Uso: python -m pipeline.cli {download|build|train|predict} ...

  build                               construye las tablas de los experimentos 10 y 20
  train {10,20,40}                    entrena el modelo del experimento y guarda modelo y métricas
  predict {10,20,40} [--entrada T]    predice con el modelo guardado sobre una tabla

El experimento 30 solo está como notebook: necesita el catálogo de salas de su autor.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from pipeline import config

EXPERIMENTOS = ["10", "20", "30", "40"]
RESULTADOS = {"10": "10_comportamiento", "20": "20_tipos_de_sala", "40": "40_permanencia_en_sala"}
TABLA_10 = config.TABLAS / "ventanas_10.parquet"
TABLA_20 = config.TABLAS / "salas_20.parquet"
TABLAS_20 = config.CORTE_A / "hk_tablas_limpias"
DATASET_40 = config.CORTE_A / "dataset_S8_supervivencia_sala.csv"


def _leer(ruta):
    ruta = Path(ruta)
    return pd.read_parquet(ruta) if ruta.suffix == ".parquet" else pd.read_csv(ruta)


def _exigir(ruta, que):
    if not Path(ruta).exists():
        raise SystemExit(f"No encuentro {ruta} ({que}). Ver data/README.md.")


def build(args):
    from pipeline.experimentos import comportamiento, tipos_sala
    config.TABLAS.mkdir(parents=True, exist_ok=True)
    _exigir(config.PROCESSED / "sessions", "datos procesados del corte B")
    ventanas = comportamiento.construir_ventanas(config.PROCESSED)
    ventanas.to_parquet(TABLA_10, index=False)
    print(f"[10] {len(ventanas):,} ventanas de {ventanas['session_id'].nunique()} sesiones -> {TABLA_10}")
    _exigir(TABLAS_20, "tablas limpias del corte A")
    salas = tipos_sala.tabla_salas(TABLAS_20)
    salas.to_parquet(TABLA_20)
    print(f"[20] {len(salas)} salas x {len(tipos_sala.CL)} variables -> {TABLA_20}")


def train(args):
    exp, res = args.experimento, config.RESULTS / RESULTADOS.get(args.experimento, "")
    if exp == "10":
        from pipeline.experimentos import comportamiento
        if not TABLA_10.exists():
            build(args)
        m = comportamiento.train(_leer(TABLA_10), config.MODELS, res, k=args.k)
        print(f"[10] {m['ventanas']:,} ventanas de combate · k = {m['k']} · silueta {m['silueta']:.3f} · "
              f"estabilidad {m['estabilidad']:.2f}")
    elif exp == "20":
        from pipeline.experimentos import tipos_sala
        _exigir(TABLAS_20, "tablas limpias del corte A")
        m = tipos_sala.train(TABLAS_20, config.MODELS, res, k=args.k)
        print(f"[20] {m['salas']} salas · k = {m['k']} · silueta {m['silueta']:.3f} · estabilidad {m['estabilidad']:.2f} · "
              + ", ".join(f"{n} {t}" for n, t in m["tamanos"].items()))
    elif exp == "40":
        from pipeline.experimentos import permanencia
        _exigir(DATASET_40, "dataset de supervivencia del corte A")
        m = permanencia.train(DATASET_40, config.MODELS, res)
        mejor = next(f for f in m["c_index_lopo"] if f["modelo"] == m["mejor_lopo"])
        print(f"[40] {m['visitas']:,} visitas · {m['censura']:.1%} censuradas · mejor en LOPO: {m['mejor_lopo']} "
              f"(C-index medio {mejor['media_lopo']:.4f})")
    else:
        raise SystemExit("El experimento 30 solo está como notebook (notebooks/30_riesgo_de_muerte.ipynb).")
    print(f"     modelo -> {config.MODELS} · métricas -> {res}")


def predict(args):
    exp = args.experimento
    if exp == "30":
        raise SystemExit("El experimento 30 solo está como notebook (notebooks/30_riesgo_de_muerte.ipynb).")
    modulo = {"10": "comportamiento", "20": "tipos_sala", "40": "permanencia"}[exp]
    mod = __import__(f"pipeline.experimentos.{modulo}", fromlist=[modulo])
    modelo = config.MODELS / f"{RESULTADOS[exp]}.joblib"
    if not modelo.exists():
        raise SystemExit(f"No hay modelo guardado: ejecuta antes `python -m pipeline.cli train {exp}`.")
    defecto = {"10": TABLA_10, "20": TABLA_20, "40": DATASET_40}[exp]
    tabla = _leer(args.entrada or defecto)
    if exp == "10" and not args.todas:
        tabla = mod.combate(tabla)
    pred = mod.predict(modelo, tabla)
    salida = Path(args.salida) if args.salida else config.RESULTS / RESULTADOS[exp] / "predicciones.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(salida, index=exp == "20")
    print(f"[{exp}] {len(pred):,} filas -> {salida}")
    columna = {"10": "estilo", "20": "tipo_sala"}.get(exp)
    if columna:
        print(pred[columna].value_counts().to_string())
    else:
        print(pred[["riesgo", "t_mediano_salida_s", "prob_salida_30s"]].describe().round(3).to_string())


def main(argv=None):
    for flujo in (sys.stdout, sys.stderr):        # tildes legibles también al redirigir la salida en Windows
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="pipeline", description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="orden", required=True)
    sub.add_parser("download", help="descarga los datos procesados publicados")
    sub.add_parser("build", help="construye las tablas de los experimentos 10 y 20")
    p = sub.add_parser("train", help="entrena el modelo de un experimento")
    p.add_argument("experimento", choices=EXPERIMENTOS)
    p.add_argument("--k", type=int, default=None, help="[10, 20] fija el número de grupos (por defecto, la regla del notebook)")
    p = sub.add_parser("predict", help="predice con un modelo guardado sobre una tabla")
    p.add_argument("experimento", choices=EXPERIMENTOS)
    p.add_argument("--entrada", help="tabla .parquet o .csv (por defecto, la del experimento)")
    p.add_argument("--salida", help="csv de salida (por defecto, en results/)")
    p.add_argument("--todas", action="store_true", help="[10] predice también las ventanas sin enemigos vivos")
    args = parser.parse_args(argv)

    if args.orden == "download":
        raise SystemExit("La descarga se activará cuando se publique la release de datos. "
                         "Mientras tanto, coloca data/ como indica data/README.md.")
    {"build": build, "train": train, "predict": predict}[args.orden](args)


if __name__ == "__main__":
    main()
