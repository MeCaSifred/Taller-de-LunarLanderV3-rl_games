"""
Script de búsqueda automática de la mejor configuración
para Q-Learning y DQN en LunarLander-v3.

Instalación:
    pip install gymnasium[box2d] torch numpy matplotlib

Uso:
    python buscar_mejores_params.py

Al terminar genera:
    resultados_busqueda/
    ├── resumen_qlearning.png       ← comparación visual de todas las configs
    ├── resumen_dqn.png
    ├── MEJOR_qlearning.png         ← gráfica detallada del ganador
    ├── MEJOR_dqn.png
    └── reporte.txt                 ← tabla completa con todas las métricas
"""

import random
import time
from collections import defaultdict, deque
from pathlib import Path
from itertools import product

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
import torch.optim as optim

OUT = Path("resultados_busqueda")
OUT.mkdir(exist_ok=True)
ENV_ID = "LunarLander-v3"

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIONES A PROBAR
# ─────────────────────────────────────────────────────────────────────────────

# Cada dict es una configuración a probar.
# Empieza con pocas combinaciones para no tardar horas.
# Puedes agregar más filas si tienes tiempo.

QLEARNING_CONFIGS = [
    {"n_bins": 10, "lr": 0.10, "epsilon_decay": 0.9995, "episodes": 20_000},
    {"n_bins": 10, "lr": 0.15, "epsilon_decay": 0.9995, "episodes": 20_000},
    {"n_bins": 12, "lr": 0.10, "epsilon_decay": 0.9998, "episodes": 20_000},
    {"n_bins": 12, "lr": 0.05, "epsilon_decay": 0.9998, "episodes": 20_000},
    {"n_bins": 14, "lr": 0.10, "epsilon_decay": 0.9999, "episodes": 20_000},
]

DQN_CONFIGS = [
    {"lr": 1e-3,  "hidden": 128, "epsilon_decay": 0.995, "episodes": 600},
    {"lr": 5e-4,  "hidden": 128, "epsilon_decay": 0.995, "episodes": 600},
    {"lr": 5e-4,  "hidden": 256, "epsilon_decay": 0.998, "episodes": 600},
    {"lr": 1e-4,  "hidden": 256, "epsilon_decay": 0.998, "episodes": 600},
    {"lr": 5e-4,  "hidden": 128, "epsilon_decay": 0.999, "episodes": 600},
]

# ─────────────────────────────────────────────────────────────────────────────
# Q-LEARNING
# ─────────────────────────────────────────────────────────────────────────────

_OBS_BOUNDS = np.array([
    [-1.5,  1.5], [-0.5,  1.5], [-5.0,  5.0],
    [-5.0,  5.0], [-3.14, 3.14], [-5.0,  5.0],
])
_N_ACTIONS = 4


class QLearningAgent:
    def __init__(self, env_id, *, n_bins=10, lr=0.1, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.9995):
        self.env_id = env_id
        self.n_bins = n_bins
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self._bins = [np.linspace(lo, hi, n_bins + 1)[1:-1] for lo, hi in _OBS_BOUNDS]
        self.q_table = defaultdict(lambda: np.zeros(_N_ACTIONS))

    def discretize(self, obs):
        continuous = np.clip(obs[:6], _OBS_BOUNDS[:, 0], _OBS_BOUNDS[:, 1])
        indices = [int(np.digitize(continuous[i], self._bins[i])) for i in range(6)]
        indices += [int(obs[6]), int(obs[7])]
        return tuple(indices)

    def select_action(self, state, *, deterministic=False):
        if not deterministic and np.random.random() < self.epsilon:
            return np.random.randint(_N_ACTIONS)
        return int(np.argmax(self.q_table[state]))

    def _update(self, state, action, reward, next_state, done):
        best_next = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_error = (reward + self.gamma * best_next) - self.q_table[state][action]
        self.q_table[state][action] += self.lr * td_error

    def train(self, total_episodes=20_000):
        env = gym.make(self.env_id)
        rewards_history = []
        for episode in range(1, total_episodes + 1):
            obs, _ = env.reset()
            state = self.discretize(obs)
            total_reward = 0.0
            done = False
            while not done:
                action = self.select_action(state)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                next_state = self.discretize(next_obs)
                self._update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            rewards_history.append(total_reward)
            if episode % 2000 == 0:
                avg = np.mean(rewards_history[-500:])
                print(f"    ep {episode:>6}/{total_episodes} | avg500: {avg:>8.2f} | "
                      f"best: {max(rewards_history):>8.2f} | ε: {self.epsilon:.4f}")
        env.close()
        return rewards_history


# ─────────────────────────────────────────────────────────────────────────────
# DQN
# ─────────────────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),   nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)
    def push(self, s, a, r, s2, d):
        self.buffer.append((s, a, r, s2, d))
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, env_id, *, lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
                 batch_size=64, buffer_capacity=100_000,
                 target_update_freq=10, hidden=128):
        self.env_id = env_id
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        env = gym.make(env_id)
        state_dim  = env.observation_space.shape[0]
        action_dim = int(env.action_space.n)
        env.close()

        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_net      = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn   = nn.MSELoss()
        self.buffer    = ReplayBuffer(buffer_capacity)

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return int(self.q_net(t).argmax(dim=1).item())

    def _learn(self):
        if len(self.buffer) < self.batch_size:
            return
        batch = self.buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        s  = torch.FloatTensor(np.array(states)).to(self.device)
        a  = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        r  = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        s2 = torch.FloatTensor(np.array(next_states)).to(self.device)
        d  = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        current_q = self.q_net(s).gather(1, a)
        with torch.no_grad():
            next_q = self.target_net(s2).max(dim=1, keepdim=True).values
        target_q = r + self.gamma * next_q * (1.0 - d)
        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train(self, total_episodes=600):
        env = gym.make(self.env_id)
        rewards_history = []
        for episode in range(1, total_episodes + 1):
            obs, _ = env.reset()
            total_reward = 0.0
            done = False
            while not done:
                action = self.select_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                self.buffer.push(obs, action, float(reward), next_obs, done)
                self._learn()
                obs = next_obs
                total_reward += reward
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            rewards_history.append(total_reward)
            if episode % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
            if episode % 100 == 0:
                avg = np.mean(rewards_history[-100:])
                print(f"    ep {episode:>5}/{total_episodes} | avg100: {avg:>8.2f} | "
                      f"best: {max(rewards_history):>8.2f} | ε: {self.epsilon:.4f}")
        env.close()
        return rewards_history


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────────────────────────────────────

def calcular_metricas(rewards, ventana=100):
    """Calcula todas las métricas relevantes para comparar configuraciones."""
    last_n = rewards[-ventana:]
    return {
        "best":        max(rewards),
        "avg_global":  np.mean(rewards),
        "avg_last":    np.mean(last_n),
        "std_last":    np.std(last_n),
        "ep_200":      sum(r >= 200 for r in rewards),
        "pct_200":     100 * sum(r >= 200 for r in rewards) / len(rewards),
        "best_ep":     int(np.argmax(rewards)) + 1,
        "total_ep":    len(rewards),
    }


def smooth(values, window=100):
    return [np.mean(values[max(0, i - window):i + 1]) for i in range(len(values))]


# ─────────────────────────────────────────────────────────────────────────────
# GRÁFICA DE RESUMEN (todas las configs en un solo plot)
# ─────────────────────────────────────────────────────────────────────────────

def graficar_resumen(resultados, titulo, filename, ventana=200):
    """Grafica todas las configuraciones juntas para comparar visualmente."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(titulo, fontsize=14, fontweight="bold")

    colores = plt.cm.tab10(np.linspace(0, 1, len(resultados)))
    mejor_idx = max(range(len(resultados)),
                    key=lambda i: resultados[i]["metricas"]["avg_last"])

    # ── Izquierda: curvas suavizadas ──────────────────────────────────
    ax = axes[0]
    for i, res in enumerate(resultados):
        rewards  = res["rewards"]
        s        = smooth(rewards, ventana)
        label    = res["label"]
        es_mejor = (i == mejor_idx)
        ax.plot(s, color=colores[i],
                linewidth=3 if es_mejor else 1.2,
                linestyle="-" if es_mejor else "--",
                label=("MEJOR → " + label) if es_mejor else label,
                zorder=10 if es_mejor else 1)

    ax.axhline(y=200, color="green", linestyle=":", linewidth=1.5,
               alpha=0.7, label="Umbral solución (+200)")
    ax.set_xlabel("Episodio")
    ax.set_ylabel(f"Recompensa (media móvil {ventana} ep)")
    ax.set_title("Comparación de configuraciones")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.3)

    # ── Derecha: tabla de métricas ─────────────────────────────────────
    ax2 = axes[1]
    ax2.axis("off")

    headers = ["Config", "Best", "Avg últimos 100", "Ep≥200", "% ≥200"]
    rows = []
    for i, res in enumerate(resultados):
        m = res["metricas"]
        marca = " ◄ MEJOR" if i == mejor_idx else ""
        rows.append([
            res["label"] + marca,
            f"{m['best']:.1f}",
            f"{m['avg_last']:.1f}",
            f"{m['ep_200']}",
            f"{m['pct_200']:.1f}%",
        ])

    tabla = ax2.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(8.5)
    tabla.scale(1.2, 1.8)

    # Colorear la fila ganadora
    for col in range(len(headers)):
        tabla[(mejor_idx + 1, col)].set_facecolor("#d4edda")
        tabla[(mejor_idx + 1, col)].set_text_props(fontweight="bold")
    for col in range(len(headers)):
        tabla[(0, col)].set_facecolor("#343a40")
        tabla[(0, col)].set_text_props(color="white", fontweight="bold")

    ax2.set_title("Tabla comparativa", pad=15)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Resumen guardado: {filename}")


# ─────────────────────────────────────────────────────────────────────────────
# GRÁFICA DETALLADA DEL MEJOR
# ─────────────────────────────────────────────────────────────────────────────

def graficar_mejor(rewards, config_label, metricas, color, filename, ventana=100):
    episodes = list(range(1, len(rewards) + 1))
    smoothed = smooth(rewards, ventana)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"MEJOR CONFIGURACION: {config_label}", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.fill_between(episodes, rewards, alpha=0.12, color=color)
    ax.plot(episodes, rewards, alpha=0.3, linewidth=0.6, color=color)
    ax.plot(episodes, smoothed, linewidth=2.2, color=color,
            label=f"Media movil ({ventana} ep)")
    ax.axhline(y=200, color="green", linestyle="--", linewidth=1.2,
               alpha=0.7, label="Umbral solucion (+200)")
    ax.scatter([metricas["best_ep"]], [metricas["best"]], color="red",
               zorder=5, s=80, label=f"Mejor: {metricas['best']:.1f} (ep {metricas['best_ep']})")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total")
    ax.set_title("Curva de aprendizaje")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.axis("off")
    stats = {
        "Configuracion":          config_label,
        "Total de episodios":     f"{metricas['total_ep']}",
        "Mejor recompensa":       f"{metricas['best']:.2f}  (ep {metricas['best_ep']})",
        "Peor recompensa":        f"{min(rewards):.2f}",
        "Promedio global":        f"{metricas['avg_global']:.2f}",
        "Promedio ultimos 100":   f"{metricas['avg_last']:.2f}",
        "Desv. std ultimos 100":  f"{metricas['std_last']:.2f}",
        "Episodios con >= 200":   f"{metricas['ep_200']}  ({metricas['pct_200']:.1f}%)",
    }
    y = 0.94
    ax2.text(0.05, y, "Estadisticas del mejor modelo",
             fontsize=12, fontweight="bold", transform=ax2.transAxes)
    y -= 0.10
    for key, val in stats.items():
        ax2.text(0.05, y, f"  {key}:", fontsize=9.5,
                 transform=ax2.transAxes, fontweight="semibold")
        ax2.text(0.60, y, val, fontsize=9.5,
                 transform=ax2.transAxes, color=color)
        y -= 0.10

    avg_last = metricas["avg_last"]
    verdict_y = y - 0.04
    if avg_last >= 200:
        verdict, vc = "AMBIENTE RESUELTO!", "green"
    elif avg_last >= 100:
        verdict, vc = "Aprendizaje parcial", "goldenrod"
    else:
        verdict, vc = "Necesita mas entrenamiento", "crimson"
    ax2.text(0.05, verdict_y, verdict, fontsize=11,
             fontweight="bold", transform=ax2.transAxes, color=vc)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Mejor guardado: {filename}")


# ─────────────────────────────────────────────────────────────────────────────
# REPORTE DE TEXTO
# ─────────────────────────────────────────────────────────────────────────────

def guardar_reporte(ql_resultados, dqn_resultados, filepath):
    lines = []
    lines.append("=" * 70)
    lines.append("  REPORTE DE BUSQUEDA DE HIPERPARAMETROS — LunarLander-v3")
    lines.append("=" * 70)

    for titulo, resultados in [("Q-LEARNING", ql_resultados), ("DQN", dqn_resultados)]:
        lines.append(f"\n{'─'*70}")
        lines.append(f"  {titulo}")
        lines.append(f"{'─'*70}")
        lines.append(f"{'Config':<40} {'Best':>8} {'Avg100':>8} {'Ep≥200':>8} {'%≥200':>8}")
        lines.append("-" * 70)
        mejor_idx = max(range(len(resultados)),
                        key=lambda i: resultados[i]["metricas"]["avg_last"])
        for i, res in enumerate(resultados):
            m = res["metricas"]
            marca = " <-- MEJOR" if i == mejor_idx else ""
            lines.append(
                f"{res['label']:<40} {m['best']:>8.1f} {m['avg_last']:>8.1f} "
                f"{m['ep_200']:>8} {m['pct_200']:>7.1f}%{marca}"
            )
        lines.append(f"\nGanador {titulo}: {resultados[mejor_idx]['label']}")
        m = resultados[mejor_idx]["metricas"]
        lines.append(f"  Best: {m['best']:.2f} | Avg100: {m['avg_last']:.2f} | "
                     f"Ep>=200: {m['ep_200']} ({m['pct_200']:.1f}%)")

    lines.append("\n" + "=" * 70)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  → Reporte guardado: {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    total_configs = len(QLEARNING_CONFIGS) + len(DQN_CONFIGS)
    print(f"\n{'='*65}")
    print(f"  BUSQUEDA DE HIPERPARAMETROS — {total_configs} configuraciones totales")
    print(f"  Q-Learning: {len(QLEARNING_CONFIGS)} configs × ~20k ep c/u")
    print(f"  DQN:        {len(DQN_CONFIGS)} configs × ~600 ep c/u")
    print(f"{'='*65}\n")

    # ── Q-LEARNING ────────────────────────────────────────────────────
    print("▶ BUSCANDO MEJOR Q-LEARNING...\n")
    ql_resultados = []

    for idx, cfg in enumerate(QLEARNING_CONFIGS, 1):
        label = (f"bins={cfg['n_bins']} lr={cfg['lr']} "
                 f"decay={cfg['epsilon_decay']}")
        print(f"  [{idx}/{len(QLEARNING_CONFIGS)}] {label}")
        t0 = time.time()

        agente = QLearningAgent(
            ENV_ID,
            n_bins=cfg["n_bins"],
            lr=cfg["lr"],
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=cfg["epsilon_decay"],
        )
        rewards = agente.train(total_episodes=cfg["episodes"])
        elapsed = time.time() - t0
        metricas = calcular_metricas(rewards)

        print(f"  Terminado en {elapsed/60:.1f} min | "
              f"Best: {metricas['best']:.1f} | "
              f"Avg100: {metricas['avg_last']:.1f} | "
              f"Ep>=200: {metricas['ep_200']}\n")

        ql_resultados.append({
            "label":    label,
            "rewards":  rewards,
            "metricas": metricas,
            "config":   cfg,
        })

    # Guardar resumen Q-Learning
    mejor_ql_idx = max(range(len(ql_resultados)),
                       key=lambda i: ql_resultados[i]["metricas"]["avg_last"])
    graficar_resumen(
        ql_resultados,
        titulo="Busqueda Q-Learning — LunarLander-v3",
        filename=str(OUT / "resumen_qlearning.png"),
        ventana=200,
    )
    graficar_mejor(
        rewards=ql_resultados[mejor_ql_idx]["rewards"],
        config_label=ql_resultados[mejor_ql_idx]["label"],
        metricas=ql_resultados[mejor_ql_idx]["metricas"],
        color="#1f77b4",
        filename=str(OUT / "MEJOR_qlearning.png"),
        ventana=200,
    )

    # ── DQN ───────────────────────────────────────────────────────────
    print("\n▶ BUSCANDO MEJOR DQN...\n")
    dqn_resultados = []

    for idx, cfg in enumerate(DQN_CONFIGS, 1):
        label = (f"lr={cfg['lr']} h={cfg['hidden']} "
                 f"decay={cfg['epsilon_decay']}")
        print(f"  [{idx}/{len(DQN_CONFIGS)}] {label}")
        t0 = time.time()

        agente = DQNAgent(
            ENV_ID,
            lr=cfg["lr"],
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=cfg["epsilon_decay"],
            batch_size=64,
            buffer_capacity=100_000,
            target_update_freq=10,
            hidden=cfg["hidden"],
        )
        rewards = agente.train(total_episodes=cfg["episodes"])
        elapsed = time.time() - t0
        metricas = calcular_metricas(rewards)

        print(f"  Terminado en {elapsed/60:.1f} min | "
              f"Best: {metricas['best']:.1f} | "
              f"Avg100: {metricas['avg_last']:.1f} | "
              f"Ep>=200: {metricas['ep_200']}\n")

        dqn_resultados.append({
            "label":    label,
            "rewards":  rewards,
            "metricas": metricas,
            "config":   cfg,
        })

    # Guardar resumen DQN
    mejor_dqn_idx = max(range(len(dqn_resultados)),
                        key=lambda i: dqn_resultados[i]["metricas"]["avg_last"])
    graficar_resumen(
        dqn_resultados,
        titulo="Busqueda DQN — LunarLander-v3",
        filename=str(OUT / "resumen_dqn.png"),
        ventana=50,
    )
    graficar_mejor(
        rewards=dqn_resultados[mejor_dqn_idx]["rewards"],
        config_label=dqn_resultados[mejor_dqn_idx]["label"],
        metricas=dqn_resultados[mejor_dqn_idx]["metricas"],
        color="#d62728",
        filename=str(OUT / "MEJOR_dqn.png"),
        ventana=50,
    )

    # ── REPORTE FINAL ─────────────────────────────────────────────────
    guardar_reporte(ql_resultados, dqn_resultados, OUT / "reporte.txt")

    print(f"\n{'='*65}")
    print(f"  BUSQUEDA COMPLETADA")
    print(f"  Mejor Q-Learning : {ql_resultados[mejor_ql_idx]['label']}")
    m = ql_resultados[mejor_ql_idx]["metricas"]
    print(f"    Best={m['best']:.1f}  Avg100={m['avg_last']:.1f}  Ep>=200={m['ep_200']}")
    print(f"  Mejor DQN        : {dqn_resultados[mejor_dqn_idx]['label']}")
    m = dqn_resultados[mejor_dqn_idx]["metricas"]
    print(f"    Best={m['best']:.1f}  Avg100={m['avg_last']:.1f}  Ep>=200={m['ep_200']}")
    print(f"\n  Archivos en: {OUT}/")
    print(f"    resumen_qlearning.png  — comparacion de las {len(QLEARNING_CONFIGS)} configs")
    print(f"    resumen_dqn.png        — comparacion de las {len(DQN_CONFIGS)} configs")
    print(f"    MEJOR_qlearning.png    — detalle del ganador Q-Learning")
    print(f"    MEJOR_dqn.png          — detalle del ganador DQN")
    print(f"    reporte.txt            — tabla completa de metricas")
    print(f"{'='*65}\n")
