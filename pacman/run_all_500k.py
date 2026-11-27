"""
Lanza los 3 experimentos de generalización a fantasmas (DQN vs PPO), todos con el mismo presupuesto:

  1. ghost_500k_chaser          entrena solo con 'chaser'
  2. ghost_500k_mix4            entrena con los 4 fantasmas (se sortea uno por episodio)
  3. ghost_500k_holdout_random  entrena con chaser, ambusher y patrol (random NO se ve en el entrenamiento)

Los tres se evalúan contra los 4 fantasmas. Corren EN PARALELO (un proceso cada uno) y al final se arman
los gráficos comparativos (mezcla vs solo chaser, y holdout vs solo chaser).

Uso (desde pacman/):
    python run_all_500k.py                      # 500.000 pasos, 3 semillas, 100 episodios de evaluación
    python run_all_500k.py --sequential         # uno por vez (más lento, menos carga)
    python run_all_500k.py --timesteps 2000 --seeds 1 --eval-episodes 5 --prefix-tag test   # prueba rápida

Si se corta (Ctrl+C, se apagó la compu), volvé a correr el MISMO comando: usa --resume y completa solo las
semillas que faltan; cada semilla terminada ya quedó guardada en su JSON.

Cada experimento escribe su progreso en <prefijo>.log.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "experiment_ghost_generalization.py"
ALL = "chaser,ambusher,patrol,random"

JOBS = [
    ("chaser", "chaser"),
    ("mix4", ALL),
    ("holdout_random", "chaser,ambusher,patrol"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--sequential", action="store_true", help="correr los experimentos uno por vez")
    p.add_argument("--threads", type=int, default=None, help="hilos de torch por proceso (default: cores // 3)")
    p.add_argument("--prefix-tag", default="500k", help="parte del nombre de los archivos de salida")
    args = p.parse_args()

    cores = os.cpu_count() or 3
    threads = args.threads or (max(1, cores // len(JOBS)) if not args.sequential else cores)

    def prefix(name: str) -> str:
        return f"ghost_{args.prefix_tag}_{name}"

    def cmd(name: str, train: str, extra=()):
        return [
            sys.executable, str(SCRIPT),
            "--train-policies", train, "--out-prefix", prefix(name),
            "--timesteps", str(args.timesteps), "--seeds", str(args.seeds),
            "--eval-episodes", str(args.eval_episodes), "--threads", str(threads), "--resume", *extra,
        ]

    t0 = time.time()
    procs = []
    try:
        for name, train in JOBS:
            log = open(f"{prefix(name)}.log", "a", buffering=1)
            print(f"Lanzando {prefix(name)}  (entrena con: {train}) -> log: {prefix(name)}.log")
            proc = subprocess.Popen(cmd(name, train), stdout=log, stderr=subprocess.STDOUT)
            if args.sequential:
                proc.wait()
                if proc.returncode != 0:
                    raise SystemExit(f"{prefix(name)} terminó con error; mirá {prefix(name)}.log")
            else:
                procs.append((name, proc))

        # espera (modo paralelo)
        for name, proc in procs:
            proc.wait()
            status = "OK" if proc.returncode == 0 else f"ERROR (código {proc.returncode}, mirá {prefix(name)}.log)"
            print(f"  {prefix(name)}: {status}  [{(time.time() - t0) / 60:.1f} min]")
    except KeyboardInterrupt:
        for _, proc in procs:
            proc.terminate()
        raise SystemExit("\nInterrumpido. Volvé a correr el mismo comando para completar las semillas que faltan.")

    # gráficos comparativos contra el entrenamiento solo con 'chaser'
    for name, train in JOBS[1:]:
        subprocess.run(
            [sys.executable, str(SCRIPT), "--plot-only", "--train-policies", train,
             "--out-prefix", prefix(name), "--compare-with", prefix("chaser")],
            check=False,
        )

    print(f"\nListo en {(time.time() - t0) / 60:.1f} min. Archivos generados en {os.getcwd()}:")
    for name, _ in JOBS:
        print(f"  {prefix(name)}_results.json | {prefix(name)}_comparison.png")
    for name, _ in JOBS[1:]:
        print(f"  {prefix(name)}_vs_{prefix('chaser')}.png   (comparativo para la diapositiva)")


if __name__ == "__main__":
    main()
