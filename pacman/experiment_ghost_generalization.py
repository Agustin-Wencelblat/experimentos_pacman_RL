"""
Experimento: generalización a distintos tipos de fantasma (DQN vs PPO).

Pregunta
--------
Si entrenamos al agente SOLO contra el fantasma "chaser" (el que trae el entorno
por defecto en MAPA), ¿qué tan bien juega cuando el fantasma se comporta distinto?
¿Generaliza igual DQN que PPO?

Diseño (para que la comparación sea justa)
------------------------------------------
- Misma observación para ambos:  full_info_obs=True
- Mismo mapa (MAPA), mismos max_steps / ghost_chase_prob, misma recompensa base.
- Mismo presupuesto de entrenamiento (timesteps) para ambos.
- Entrenamiento: 1 fantasma "chaser" (MAPA tiene una sola 'G', y la política por
  defecto del primer fantasma es "chaser").
- Evaluación: mismos episodios (semillas 5000+i) contra "chaser", "ambusher",
  "patrol" y "random". Ambos algoritmos en modo greedy (PPO deterministic=True,
  DQN epsilon=0).
- N semillas de entrenamiento por algoritmo; se reporta media ± desvío entre semillas.

Métricas: % de episodios en que lo atrapan, % de bolitas comidas, % de victorias
y recompensa media. (Con presupuestos chicos las victorias pueden ser 0%, por eso
se reportan también las bolitas comidas.)

Uso
---
    python experiment_ghost_generalization.py --smoke                      # prueba rápida (~1 min)
    python experiment_ghost_generalization.py --timesteps 20000 --seeds 1 --eval-episodes 20   # medir tiempos
    python experiment_ghost_generalization.py --timesteps 500000 --seeds 3 --eval-episodes 100 # corrida final

Agregar semillas sin recalcular las anteriores (suma al JSON existente):
    python experiment_ghost_generalization.py --seeds 3 --seed-start 3 --timesteps 500000 --eval-episodes 100

Entrenar con una MEZCLA de fantasmas (se sortea uno por episodio) y comparar contra 'solo chaser':
    python experiment_ghost_generalization.py --train-policies chaser,ambusher,patrol,random --timesteps 500000 --seeds 3
    python experiment_ghost_generalization.py --plot-only --train-policies chaser,ambusher,patrol,random --compare-with ghost_generalization

Regenerar solo tabla y gráfico:  python experiment_ghost_generalization.py --plot-only

Genera `ghost_generalization_results.json` y `ghost_generalization_comparison.png`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Callable, Dict, List

import numpy as np
import matplotlib

matplotlib.use("Agg")  # no abre ventanas; solo guarda el PNG
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from maps import MAPA
from env import PacmanEnv
import train_dqn as td
from train_dqn import DQNConfig, train_dqn

# ---------------------------------------------------------------------------
# Configuración común
# ---------------------------------------------------------------------------
MAX_STEPS = 100
GHOST_CHASE_PROB = 0.7
FULL_INFO_OBS = True
EVAL_POLICIES = ["chaser", "ambusher", "patrol", "random"]
EVAL_SEED_BASE = 5000
METRICS = ["caught", "pellets", "win", "reward"]
METRIC_LABELS = {
    "caught": "Capturas (%)",
    "pellets": "Bolitas comidas (%)",
    "win": "Victorias (%)",
    "reward": "Recompensa media",
}


def make_env(ghost_policies=None) -> PacmanEnv:
    return PacmanEnv(
        MAPA,
        max_steps=MAX_STEPS,
        ghost_chase_prob=GHOST_CHASE_PROB,
        ghost_policies=ghost_policies,
        full_info_obs=FULL_INFO_OBS,
    )


class MixedGhostEnv(PacmanEnv):
    """PacmanEnv que sortea la política del fantasma al inicio de cada episodio."""

    def __init__(self, policies):
        super().__init__(
            MAPA, max_steps=MAX_STEPS, ghost_chase_prob=GHOST_CHASE_PROB,
            ghost_policies=policies[0], full_info_obs=FULL_INFO_OBS,
        )
        self.mix = list(policies)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        pol = self.mix[int(self.np_random.integers(len(self.mix)))]
        self.ghost_policies = [pol for _ in self.ghost_starts]
        info["ghost_policies"] = list(self.ghost_policies)
        return obs, info


TRAIN_POLICIES: List[str] = ["chaser"]  # se completa en main() según --train-policies


def make_train_env() -> PacmanEnv:
    """Entorno de entrenamiento: un solo tipo de fantasma, o una mezcla sorteada por episodio."""
    if len(TRAIN_POLICIES) == 1:
        return make_env(TRAIN_POLICIES[0])
    return MixedGhostEnv(TRAIN_POLICIES)


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def train_dqn_agent(seed: int, timesteps: int) -> Callable[[np.ndarray], int]:
    """Entrena DQN con la implementación del repo y devuelve una política greedy."""
    cfg = DQNConfig(
        seed=seed,
        max_steps=MAX_STEPS,
        ghost_chase_prob=GHOST_CHASE_PROB,
        full_info_obs=FULL_INFO_OBS,
        total_timesteps=timesteps,
        learning_starts=min(2_000, max(100, timesteps // 10)),
        save_path="",
        show_plots=False,
        eval_episodes=10,  # train_dqn hace una evaluación final propia; la dejamos corta
    )
    q_net, _ = train_dqn(cfg)
    q_net.eval()
    device = next(q_net.parameters()).device

    def act(obs: np.ndarray) -> int:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            return int(torch.argmax(q_net(x), dim=1).item())

    return act


def train_ppo_agent(seed: int, timesteps: int) -> Callable[[np.ndarray], int]:
    """Entrena PPO (SB3) con los mismos hiperparámetros que train.py."""
    vec_env = make_vec_env(make_train_env, n_envs=8, seed=seed)
    model = PPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs=dict(net_arch=[128, 128]),
        n_steps=256,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=seed,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    vec_env.close()

    def act(obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return act


# ---------------------------------------------------------------------------
# Evaluación (idéntica para ambos algoritmos)
# ---------------------------------------------------------------------------
def evaluate(act: Callable[[np.ndarray], int], ghost_policy: str, n_episodes: int) -> Dict[str, float]:
    env = make_env(ghost_policies=ghost_policy)
    total_pellets = env.total_pellets_init
    caught, win, pellets, rewards = [], [], [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + i)
        done, ep_r, info = False, 0.0, {}
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            ep_r += r
            done = term or trunc
        caught.append(float(info["caught"]))
        win.append(float(info["win"]))
        pellets.append(1.0 - info["pellets_left"] / total_pellets)
        rewards.append(ep_r)
    return {
        "caught": 100 * float(np.mean(caught)),
        "pellets": 100 * float(np.mean(pellets)),
        "win": 100 * float(np.mean(win)),
        "reward": float(np.mean(rewards)),
    }


# ---------------------------------------------------------------------------
# Resumen y gráfico
# ---------------------------------------------------------------------------
def summarize(results: dict) -> dict:
    """results[algo][policy] = lista (una por semilla) de dicts de métricas."""
    summary = {}
    for algo, by_policy in results.items():
        summary[algo] = {}
        for pol, runs in by_policy.items():
            summary[algo][pol] = {
                m: (float(np.mean([r[m] for r in runs])), float(np.std([r[m] for r in runs])))
                for m in METRICS
            }
    return summary


def print_table(summary: dict, n_seeds: int, n_eval: int, train_policies=None) -> None:
    train_policies = train_policies or ["chaser"]
    print("\n" + "=" * 86)
    print(f"RESULTADOS (media ± desvío entre {n_seeds} semilla(s); {n_eval} episodios por evaluación)")
    print(f"Entrenado con: {', '.join(train_policies)}. Evaluado contra cada tipo de fantasma.")
    print("=" * 86)
    for m in METRICS:
        print(f"\n{METRIC_LABELS[m]}")
        print(f"{'':8s}" + "".join(f"{p:>16s}" for p in EVAL_POLICIES))
        for algo in summary:
            row = "".join(
                f"{summary[algo][p][m][0]:>9.1f} ±{summary[algo][p][m][1]:>4.1f}" for p in EVAL_POLICIES
            )
            print(f"{algo:8s}{row}")
    print(
        f"\nOjo: con {n_eval} episodios el error estándar binomial es ~"
        f"{100 * 0.5 / np.sqrt(n_eval):.1f} pp; diferencias menores no son distinguibles."
    )


def plot(summary: dict, path: str, n_seeds: int, train_policies=None) -> None:
    train_policies = train_policies or ["chaser"]
    train_txt = "solo vs 'chaser'" if train_policies == ["chaser"] else "con mezcla: " + ", ".join(train_policies)
    colors = {"DQN": "#2a78d6", "PPO": "#eb6834"}  # azul / naranja (validados: CVD ΔE>24)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    x = np.arange(len(EVAL_POLICIES))
    w = 0.36
    for ax, metric, title in zip(
        axes, ["pellets", "caught"], ["Bolitas comidas (%)", "Capturas (% de episodios)"]
    ):
        for k, algo in enumerate(summary):
            means = [summary[algo][p][metric][0] for p in EVAL_POLICIES]
            stds = [summary[algo][p][metric][1] for p in EVAL_POLICIES]
            bars = ax.bar(
                x + (k - 0.5) * w, means, w - 0.03,
                # los % no pasan de [0, 100]: se recortan las barras de error a ese rango
                yerr=[[min(s, m) for m, s in zip(means, stds)],
                      [min(s, 100 - m) for m, s in zip(means, stds)]] if n_seeds > 1 else None,
                color=colors.get(algo, "#888888"), label=algo, capsize=3,
                error_kw=dict(ecolor="#52514e", lw=1),
            )
            for b, v, s in zip(bars, means, stds):
                # el número va por encima del extremo superior de la barra de error
                top = v + (min(s, 100 - v) if n_seeds > 1 else 0.0)
                ax.text(b.get_x() + b.get_width() / 2, top + 1.5, f"{v:.0f}", ha="center",
                        va="bottom", fontsize=8, color="#52514e")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p}\n(entrenamiento)" if p in train_policies else p for p in EVAL_POLICIES])
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.set_ylim(0, 112)  # espacio extra arriba para barras de error + números
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    # Leyenda a nivel figura, fuera de los ejes (no tapa barras)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=len(labels),
               bbox_to_anchor=(0.99, 0.99))
    tp_list = list(train_policies) if train_policies else ["chaser"]
    plot_title = ("Generalización a otros fantasmas" if tp_list == ["chaser"]
                  else "Robustez entre fantasmas" if "random" in tp_list
                  else "Transferencia a un fantasma no visto")
    fig.suptitle(
        f"{plot_title} (entrenado {train_txt}; {n_seeds} semilla(s), media ± desvío)",
        fontsize=11, x=0.01, y=0.99, ha="left",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Gráfico guardado en {path}")


def plot_compare(base: dict, mix: dict, path: str, n_base: int, n_mix: int, mix_train) -> None:
    """Compara entrenar solo con 'chaser' (base) vs entrenar con mezcla (mix), por algoritmo."""
    colors = {"DQN": "#2a78d6", "PPO": "#eb6834"}
    metrics = [("pellets", "Bolitas comidas (%)"), ("caught", "Capturas (% de episodios)")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey=True)
    x = np.arange(len(EVAL_POLICIES))
    w = 0.36
    for j, algo in enumerate(["DQN", "PPO"]):
        for i, (metric, mtitle) in enumerate(metrics):
            ax = axes[i][j]
            for k, (summ, n, alpha) in enumerate([(base, n_base, 0.45), (mix, n_mix, 1.0)]):
                means = [summ[algo][p][metric][0] for p in EVAL_POLICIES]
                stds = [summ[algo][p][metric][1] for p in EVAL_POLICIES]
                bars = ax.bar(
                    x + (k - 0.5) * w, means, w - 0.03, color=colors[algo], alpha=alpha,
                    yerr=[[min(s, m) for m, s in zip(means, stds)],
                          [min(s, 100 - m) for m, s in zip(means, stds)]] if n > 1 else None,
                    capsize=3, error_kw=dict(ecolor="#52514e", lw=1),
                )
                for b, v, s in zip(bars, means, stds):
                    top = v + (min(s, 100 - v) if n > 1 else 0.0)
                    ax.text(b.get_x() + b.get_width() / 2, top + 1.5, f"{v:.0f}", ha="center",
                            va="bottom", fontsize=8, color="#52514e")
            ax.set_xticks(x)
            ax.set_xticklabels(EVAL_POLICIES)
            ax.set_title(f"{algo} · {mtitle}", loc="left", fontsize=11, pad=10)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
    from matplotlib.patches import Patch
    fig.legend(
        [Patch(facecolor="#6b6b6b", alpha=0.45), Patch(facecolor="#6b6b6b")],
        ["Entrenado solo con 'chaser'", "Entrenado con mezcla: " + ", ".join(mix_train)],
        frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.005, 0.955),
    )
    # exp. 2 (los 4 vistos) mide robustez; exp. 3 (random afuera) mide transferencia
    cmp_title = ("¿Mejora la robustez entrenando con varios fantasmas?" if "random" in mix_train
                 else "¿Se transfiere lo aprendido a un fantasma no visto (random)?")
    fig.suptitle(
        f"{cmp_title} ({n_base} y {n_mix} semillas, media ± desvío)",
        fontsize=11, x=0.01, y=0.995, ha="left",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Gráfico comparativo guardado en {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def n_runs(raw: dict) -> int:
    return len(raw["DQN"]["chaser"])


def save_json(path: str, args, seed_list, results) -> None:
    meta = {**vars(args), "seed_list": seed_list, "seeds": len(seed_list)}
    with open(path, "w") as f:
        json.dump({"args": meta, "raw": results, "summary": summarize(results)}, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=500_000, help="pasos de entrenamiento por algoritmo y semilla")
    p.add_argument("--seeds", type=int, default=3, help="cantidad de semillas de entrenamiento por algoritmo")
    p.add_argument("--seed-start", type=int, default=0,
                   help="primera semilla (usa seed-start..seed-start+seeds-1). Si ya existe el JSON de "
                        "resultados, los nuevos se SUMAN a los anteriores (mismos timesteps y eval-episodes)")
    p.add_argument("--eval-episodes", type=int, default=100, help="episodios de evaluación por política de fantasma")
    p.add_argument("--threads", type=int, default=None,
                   help="hilos de torch por proceso (útil al correr varios experimentos en paralelo)")
    p.add_argument("--resume", action="store_true",
                   help="si ya hay un JSON, entrena solo las semillas que faltan en vez de abortar")
    p.add_argument("--smoke", action="store_true", help="prueba rápida (3000 pasos, 1 semilla, 10 episodios)")
    p.add_argument("--train-policies", default="chaser",
                   help="fantasmas de entrenamiento, separados por coma. Con más de uno, se sortea uno por "
                        "episodio (ej: chaser,ambusher,patrol,random). Default: chaser")
    p.add_argument("--out-prefix", default=None,
                   help="prefijo de los archivos de salida (default: ghost_generalization si se entrena solo "
                        "con chaser, ghost_mix si no)")
    p.add_argument("--plot-only", action="store_true",
                   help="no entrena: regenera tabla y gráfico desde <out-prefix>_results.json")
    p.add_argument("--compare-with", default=None, metavar="PREFIJO",
                   help="con --plot-only: arma el gráfico comparativo contra los resultados de ese prefijo "
                        "(los de entrenar solo con chaser, p. ej. ghost_generalization)")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    args.train_policies = [s.strip() for s in args.train_policies.split(",") if s.strip()]
    bad = [s for s in args.train_policies if s not in EVAL_POLICIES]
    if bad or not args.train_policies:
        raise SystemExit(f"--train-policies inválido {bad}; opciones: {', '.join(EVAL_POLICIES)}")
    if args.out_prefix is None:
        args.out_prefix = "ghost_generalization" if args.train_policies == ["chaser"] else "ghost_mix"
    json_path = f"{args.out_prefix}_results.json"

    if args.plot_only:
        with open(json_path) as f:
            saved = json.load(f)
        summary = summarize(saved["raw"])
        n_seeds, n_eval = n_runs(saved["raw"]), saved["args"]["eval_episodes"]
        tp = saved["args"].get("train_policies", ["chaser"])
        print_table(summary, n_seeds, n_eval, tp)
        plot(summary, f"{args.out_prefix}_comparison.png", n_seeds, tp)
        if args.compare_with:
            with open(f"{args.compare_with}_results.json") as f:
                base = json.load(f)
            plot_compare(summarize(base["raw"]), summary, f"{args.out_prefix}_vs_{os.path.basename(args.compare_with)}.png",
                         n_runs(base["raw"]), n_seeds, tp)
        return
    if args.smoke:
        args.timesteps, args.seeds, args.eval_episodes = 3_000, 1, 10

    # Fantasmas de entrenamiento (PPO usa make_train_env; DQN, vía el parche de su fábrica de entornos)
    TRAIN_POLICIES[:] = args.train_policies
    if args.train_policies != ["chaser"]:
        td.make_pacman_env = lambda cfg, mapa=None: make_train_env()
    print(f"Fantasmas de entrenamiento: {args.train_policies}")

    trainers = {"DQN": train_dqn_agent, "PPO": train_ppo_agent}
    results: Dict[str, Dict[str, List[dict]]] = {
        a: {pol: [] for pol in EVAL_POLICIES} for a in trainers
    }
    seed_list: List[int] = []
    todo: List[int] = list(range(args.seed_start, args.seed_start + args.seeds))

    # Si ya hay resultados previos, se suman (para agregar semillas sin recalcular)
    if os.path.exists(json_path) and not args.smoke:
        with open(json_path) as f:
            saved = json.load(f)
        old = saved["args"]
        if old["timesteps"] != args.timesteps or old["eval_episodes"] != args.eval_episodes:
            raise SystemExit(
                f"{json_path} se hizo con timesteps={old['timesteps']}, eval_episodes={old['eval_episodes']}; "
                "no se pueden mezclar con otros valores. Usá otro --out-prefix o los mismos valores."
            )
        if old.get("train_policies", ["chaser"]) != args.train_policies:
            raise SystemExit(
                f"{json_path} se entrenó con {old.get('train_policies', ['chaser'])}, no con {args.train_policies}. "
                "Usá otro --out-prefix."
            )
        seed_list = list(old.get("seed_list", range(old["seeds"])))
        repeated = [s for s in todo if s in seed_list]
        if repeated and not args.resume:
            raise SystemExit(
                f"Las semillas {repeated} ya están en {json_path} (tiene {seed_list}). "
                "Usá --seed-start con una semilla nueva, o --resume para completar solo las que faltan."
            )
        todo = [s for s in todo if s not in seed_list]
        results = saved["raw"]
        print(f"Se suman a los resultados existentes (semillas {seed_list}).")

    t0 = time.time()
    for seed in todo:
        for algo, trainer in trainers.items():
            t1 = time.time()
            print(f"\n>>> {algo} | semilla {seed} | {args.timesteps} pasos")
            act = trainer(seed, args.timesteps)
            print(f"    entrenado en {time.time() - t1:.0f}s; evaluando...")
            for pol in EVAL_POLICIES:
                res = evaluate(act, pol, args.eval_episodes)
                results[algo][pol].append(res)
                print(
                    f"    vs {pol:9s} capturas {res['caught']:5.1f}% | bolitas {res['pellets']:5.1f}% | "
                    f"victorias {res['win']:5.1f}% | R {res['reward']:6.2f}"
                )
        seed_list.append(seed)
        save_json(json_path, args, seed_list, results)  # se guarda tras cada semilla completa

    summary = summarize(results)
    print_table(summary, len(seed_list), args.eval_episodes, args.train_policies)
    plot(summary, f"{args.out_prefix}_comparison.png", len(seed_list), args.train_policies)
    print(f"\nSemillas incluidas: {seed_list}")
    print(f"Tiempo total de esta corrida: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
