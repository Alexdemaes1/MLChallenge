"""Tabla de características de diseño por sala, reconstruida desde las sesiones grabadas.

Sustituye al catálogo `scenes/<escena>.json` (schema §7), que no llegó a implementarse (plan.md, fase 6).
Lo que sale de aquí es lo OBSERVADO en las sesiones, no la definición completa del juego:
  - enemigos: todos los presentes al entrar (`enemy_spawn`, incluidos los ya muertos), unión entre sesiones;
  - salidas: puertas usadas o por las que se entró (`scene_exit` / `scene_enter`);
  - tamaño: caja que recorrió el héroe (`frames.csv`), no `sceneWidth/Height`;
  - peligros: solo los que hicieron daño o provocaron respawn (`hit_taken`, `hazard_respawn`).

Uso:  python tools/scene_features.py [carpeta_HKTelemetry] [carpeta_salida]
Salida: rooms.csv (una fila por sala) y room_enemies.csv (una fila por enemigo y sala).
"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("USERPROFILE", "~")) / "AppData/LocalLow/Team Cherry/Hollow Knight/HKTelemetry"
HAZARD_DMG = {2: "spikes", 3: "acid", 4: "lava", 5: "pit"}  # DamageHero.hazardType (1 = daño normal)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("export/salas")
    out.mkdir(parents=True, exist_ok=True)

    info = {}                                   # scene -> {map_zone, scene_type}
    sessions = defaultdict(set)
    visits = defaultdict(int)
    enemies = defaultdict(dict)                 # scene -> key -> fila
    gates = defaultdict(set)
    neighbors = defaultdict(set)
    breakables = defaultdict(set)
    hazards = defaultdict(set)
    boss = set()
    bbox = {}                                   # scene -> [xmin, ymin, xmax, ymax]

    dirs = sorted(d for d in root.iterdir() if d.is_dir() and (d / "events.jsonl.gz").exists())
    for d in dirs:
        sid = d.name
        # Los enemy_spawn de una sala llegan durante la carga (entre scene_exit y la siguiente scene_enter)
        # con `scene` y el prefijo de `key` de la sala ANTERIOR: se guardan y se asignan a la que entra.
        pending, current = [], None

        def add_enemy(s, p):
            en = p.get("enemy") or {}
            key = en.get("key") or ""
            path = key.split("/", 1)[1] if "/" in key else (en.get("name") or key)
            k = f"{s}/{path}"
            if s and k not in enemies[s]:
                enemies[s][k] = {"scene": s, "key": k, "type": en.get("type"), "name": en.get("name"),
                                 "hp": p.get("hp"), "x": p.get("x"), "y": p.get("y")}

        with gzip.open(d / "events.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                t, p, sc = e.get("type"), e.get("p") or {}, e.get("scene")
                if t == "scene_enter":
                    s = p.get("scene")
                    current = None if p.get("non_gameplay") else s
                    for q in pending:
                        add_enemy(current, q)
                    pending = []
                    if p.get("non_gameplay") or not s:
                        continue
                    info.setdefault(s, {"map_zone": p.get("map_zone"), "scene_type": p.get("scene_type")})
                    visits[s] += 1
                    sessions[s].add(sid)
                    if p.get("entry_gate"):
                        gates[s].add(p["entry_gate"])
                elif t == "scene_exit":
                    current = None
                    s = p.get("from")
                    if p.get("exit_gate"):
                        gates[s].add(p["exit_gate"])
                        if p.get("to"):
                            neighbors[s].add(p["to"])
                elif t == "enemy_spawn":
                    if current is None:
                        pending.append(p)       # en transición: es de la sala que va a entrar
                    else:
                        add_enemy(current, p)   # aparece a mitad de sala (arenas, oleadas)
                elif t == "env_break":
                    breakables[sc].add(p.get("name"))
                elif t == "hit_taken":
                    h = HAZARD_DMG.get(p.get("hazard_type"))
                    if h:
                        hazards[sc].add(h)
                elif t == "hazard_respawn":
                    if p.get("hazard"):
                        hazards[sc].add(str(p["hazard"]).lower())
                elif t == "boss_scene":
                    boss.add(sc)

        fr = d / "frames.csv.gz"
        if fr.exists():
            with gzip.open(fr, "rt", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if r["gs"] != "4" or not r["x"]:
                        continue
                    x, y = float(r["x"]), float(r["y"])
                    b = bbox.get(r["scene"])
                    if b is None:
                        bbox[r["scene"]] = [x, y, x, y]
                    else:
                        b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], y), max(b[2], x), max(b[3], y)
        print(f"  {sid}", file=sys.stderr)

    rows = []
    for s in sorted(info):
        en = list(enemies.get(s, {}).values())
        hps = [e["hp"] for e in en if isinstance(e["hp"], (int, float))]
        b = bbox.get(s)
        hz = hazards.get(s, set())
        rows.append({
            "scene": s, **info[s],
            "visits_observed": visits[s], "sessions_observed": len(sessions[s]),
            "n_enemies": len(en), "n_enemy_types": len({e["type"] for e in en}),
            "enemy_hp_total": sum(hps), "enemy_hp_max": max(hps) if hps else 0,
            "enemy_types": ";".join(sorted({str(e["type"]) for e in en})),
            "n_gates_observed": len(gates[s]), "gates": ";".join(sorted(gates[s])),
            "neighbors": ";".join(sorted(neighbors[s])),
            "n_breakables_observed": len(breakables[s]),
            "has_spikes": int("spikes" in hz), "has_acid": int("acid" in hz),
            "has_lava": int("lava" in hz), "has_pit": int("pit" in hz),
            "hazards_observed": ";".join(sorted(hz)),
            "is_boss_scene": int(s in boss),
            "hero_x_min": b and round(b[0], 2), "hero_y_min": b and round(b[1], 2),
            "hero_x_max": b and round(b[2], 2), "hero_y_max": b and round(b[3], 2),
            "hero_span_w": b and round(b[2] - b[0], 2), "hero_span_h": b and round(b[3] - b[1], 2),
        })

    with open(out / "rooms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "room_enemies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "key", "type", "name", "hp", "x", "y"])
        w.writeheader()
        for s in sorted(enemies):
            w.writerows(enemies[s].values())
    print(f"{len(dirs)} sesiones -> {len(rows)} salas, {sum(len(v) for v in enemies.values())} enemigos -> {out}")


if __name__ == "__main__":
    main()
