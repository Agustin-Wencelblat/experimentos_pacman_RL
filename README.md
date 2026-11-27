# Pacman RL: ¿qué aprende el agente? DQN vs PPO frente a distintos fantasmas

Proyecto final de Aprendizaje por Refuerzo (grupo de 5). Este repo reúne el entorno de Pacman, el código de entrenamiento
y los **tres experimentos de generalización a fantasmas** (DQN vs PPO).

## Entorno

- Grilla de 9×11 con 40 bolitas y un fantasma. Gana si come todas, pierde si lo atrapan, y tiene 100 pasos.
- Acciones: arriba, abajo, izquierda, derecha.
- Observación (`full_info_obs=True`): vector de 802 números (mapas de paredes, bolitas, Pac-Man y fantasmas + 10 variables).
- Recompensa: +1 por bolita, −0.05 por paso, −0.1 por chocar con una pared, +10 por ganar, −10 si lo atrapan. γ = 0.99.
- Cuatro políticas de fantasma (parte del entorno, no se aprenden): `chaser`, `ambusher`, `patrol`, `random` (ver `pacman/env.py`).

## Los tres experimentos

Mismo mapa, observación y recompensa; 500.000 pasos; 3 semillas de entrenamiento; 100 episodios de evaluación por fantasma
(modo greedy, semillas de evaluación 5000+i). Lo único que cambia es contra qué fantasmas se entrena.

| # | Entrenamiento | Pregunta central |
| --- | --- | --- |
| 1 | Solo `chaser` | ¿Aprende a jugar Pacman o a ganarle a ese fantasma? |
| 2 | Mezcla de los 4 (uno por episodio) | ¿La variedad lo hace más robusto, y a qué costo? |
| 3 | Mezcla sin `random` | ¿Lo aprendido se transfiere a un fantasma que nunca vio? |

### Resultados: bolitas comidas (%), media de 3 semillas

| Contra | DQN exp. 1 | DQN exp. 2 | DQN exp. 3 | PPO exp. 1 | PPO exp. 2 | PPO exp. 3 |
| --- | --- | --- | --- | --- | --- | --- |
| `chaser` | 100 | 94 | 93 | 98 | 95 | 98 |
| `ambusher` | 87 | 89 | 91 | 68 | 87 | 96 |
| `patrol` | 89 | 100 | 100 | 86 | 97 | 99 |
| `random` | 67 | 78 | 72 | 47 | 63 | 50 |

- **Exp. 1:** juegan casi perfecto contra `chaser`, pero caen al cambiar de fantasma, y PPO cae más.
- **Exp. 2:** la variedad mejora la robustez, a costa de victorias contra `chaser` (DQN 99% → 81%, PPO 93% → 74%).
  Este experimento mide robustez, no generalización: los cuatro fantasmas se vieron en el entrenamiento.
- **Exp. 3:** lo aprendido casi no se transfiere a `random` (DQN 67 → 72, PPO 47 → 50). `random` es difícil incluso entrenando con él.

Limitaciones: 3 semillas y 100 episodios (error estándar de ~5 puntos); las redes de DQN y PPO no están igualadas;
PPO se evalúa en modo determinista; un solo mapa. Las explicaciones sobre la pasividad contra `random` salen de la
cuenta de episodios agotados y no están verificadas mirando episodios.

Gráficos y datos crudos: [`results/`](results/).

## Cómo correrlo

```bash
pip install -r requirements.txt
cd pacman

# Los tres experimentos en paralelo (500.000 pasos, 3 semillas, 100 episodios). Reanudable: si se corta, repetir el mismo comando.
python run_all_500k.py

# Prueba rápida (~minutos)
python run_all_500k.py --timesteps 2000 --seeds 1 --eval-episodes 5 --prefix-tag test

# Regenerar los gráficos desde los JSON de results/ sin reentrenar
python experiment_ghost_generalization.py --plot-only --out-prefix ../results/ghost_500k_chaser
python experiment_ghost_generalization.py --plot-only --train-policies chaser,ambusher,patrol,random \
    --out-prefix ../results/ghost_500k_mix4 --compare-with ../results/ghost_500k_chaser
python experiment_ghost_generalization.py --plot-only --train-policies chaser,ambusher,patrol \
    --out-prefix ../results/ghost_500k_holdout_random --compare-with ../results/ghost_500k_chaser
```

`run_all_500k.py` escribe sus resultados en el directorio desde donde se corre (`pacman/`). Para compararlos con los de
`results/`, copiarlos allí o usar `--out-prefix`.

## Estructura

```
pacman/
  env.py                              entorno Pacman (Gymnasium) y políticas de fantasma
  maps.py                             mapas
  train.py                            entrenamiento PPO (Stable-Baselines3)
  train_dqn.py, train_multimap.py     entrenamiento DQN (Double DQN, PyTorch)
  experiment_ghost_generalization.py  un experimento (DQN y PPO, entrenamiento y evaluación contra los 4 fantasmas)
  run_all_500k.py                     lanza los tres experimentos y arma los gráficos comparativos
results/                              JSON y gráficos de las corridas de 500.000 pasos
slides/                               figuras para la presentación (mapa y fantasmas) y el script que las genera
```

## Algoritmos

| | DQN | PPO |
| --- | --- | --- |
| Implementación | PyTorch (Double DQN) | Stable-Baselines3 |
| Red | 256-256-128, ReLU | 2 capas de 128 |
| Exploración | ε-greedy, 1.0 → 0.05 en el primer 40% | política estocástica, entropía 0.01 |
| Datos | replay buffer 50.000, red objetivo cada 500 pasos | 8 entornos, rollouts de 256 pasos, 10 épocas |
| Parámetros | lr 3e-4, batch 128 | λ 0.95, clip 0.2 |
