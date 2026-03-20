"""
Script para entrenar Q-Learning y DQN en LunarLander-v3
y guardar gráficas de resultados.

Instalación:
    pip install gymnasium[box2d] torch numpy matplotlib

Uso:
    python train_and_plot.py
"""

import sys
import random
from collections import defaultdict, deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
import torch.optim as optim

# ─────────────────────────────────────────────────────────────────────────────
# Q-LEARNING AGENT (original del repo)
# ─────────────────────────────────────────────────────────────────────────────

_OBS_BOUNDS = np.array([
    [-1.5,  1.5],
    [-0.5,  1.5],
    [-5.0,  5.0],
    [-5.0,  5.0],
    [-3.14, 3.14],
    [-5.0,  5.0],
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
        self.training_episodes = 0

        self._bins = [np.linspace(lo, hi, n_bins + 1)[1:-1]
                      for lo, hi in _OBS_BOUNDS]
        self.q_table = defaultdict(lambda: np.zeros(_N_ACTIONS))

    def discretize(self, obs):
        continuous = np.clip(obs[:6], _OBS_BOUNDS[:, 0], _OBS_BOUNDS[:, 1])
        indices = [int(np.digitize(continuous[i], self._bins[i])) for i in range(6)]
        indices.append(int(obs[6]))
        indices.append(int(obs[7]))
        return tuple(indices)

    def select_action(self, state, *, deterministic=False):
        if not deterministic and np.random.random() < self.epsilon:
            return np.random.randint(_N_ACTIONS)
        return int(np.argmax(self.q_table[state]))

    def _update(self, state, action, reward, next_state, done):
        best_next = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.lr * td_error

    def train(self, total_episodes=20_000, log_interval=500):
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
            self.training_episodes += 1
            rewards_history.append(total_reward)

            if episode % log_interval == 0:
                avg = np.mean(rewards_history[-log_interval:])
                best = max(rewards_history)
                print(f"[Q-Learning] Ep {episode:>6}/{total_episodes} | "
                      f"Avg: {avg:>8.2f} | Best: {best:>8.2f} | "
                      f"ε: {self.epsilon:.4f} | States: {len(self.q_table)}")

        env.close()
        return rewards_history


# ─────────────────────────────────────────────────────────────────────────────
# DQN AGENT (con QNetwork implementada — el repo la dejó como TODO)
# ─────────────────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    Red neuronal totalmente conectada: estado → Q(s, a) para cada acción.
    Arquitectura: Linear(state_dim → hidden) → ReLU
                  Linear(hidden → hidden)     → ReLU
                  Linear(hidden → action_dim)
    """
    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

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
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.training_episodes = 0

        env = gym.make(env_id)
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = int(env.action_space.n)
        env.close()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_net = QNetwork(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.buffer = ReplayBuffer(buffer_capacity)

    def select_action(self, state, *, deterministic=False):
        if not deterministic and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return int(self.q_net(t).argmax(dim=1).item())

    def _learn(self):
        if len(self.buffer) < self.batch_size:
            return 0.0
        batch = self.buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t      = torch.FloatTensor(np.array(states)).to(self.device)
        actions_t     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_t       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        current_q = self.q_net(states_t).gather(1, actions_t)
        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(dim=1, keepdim=True).values
        target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def train(self, total_episodes=600, log_interval=25):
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
            self.training_episodes += 1
            rewards_history.append(total_reward)

            if episode % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())

            if episode % log_interval == 0:
                avg = np.mean(rewards_history[-log_interval:])
                best = max(rewards_history)
                print(f"[DQN]        Ep {episode:>6}/{total_episodes} | "
                      f"Avg: {avg:>8.2f} | Best: {best:>8.2f} | "
                      f"ε: {self.epsilon:.4f} | Buf: {len(self.buffer)}")

        env.close()
        return rewards_history


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def smooth(values, window=100):
    """Moving average."""
    return [np.mean(values[max(0, i - window):i + 1]) for i in range(len(values))]


def plot_results(rewards, title, color, filename, window=100):
    episodes = list(range(1, len(rewards) + 1))
    smoothed = smooth(rewards, window)

    best_idx = int(np.argmax(rewards))
    best_val = rewards[best_idx]
    best_ep  = best_idx + 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # ── Left: reward curve ────────────────────────────────────────────
    ax = axes[0]
    ax.fill_between(episodes, rewards, alpha=0.15, color=color)
    ax.plot(episodes, rewards, alpha=0.35, linewidth=0.7, color=color, label="Recompensa por episodio")
    ax.plot(episodes, smoothed, linewidth=2, color=color, label=f"Media móvil ({window} ep)")
    ax.axhline(y=200, color="green", linestyle="--", linewidth=1.2, alpha=0.7, label="Umbral de solución (+200)")
    ax.axhline(y=best_val, color="red", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.scatter([best_ep], [best_val], color="red", zorder=5, s=80,
               label=f"Mejor episodio: {best_val:.1f} (ep {best_ep})")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total")
    ax.set_title("Curva de aprendizaje")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Right: statistics ─────────────────────────────────────────────
    ax2 = axes[1]
    ax2.axis("off")

    last_n = min(100, len(rewards))
    stats = {
        "Total de episodios":   f"{len(rewards)}",
        "Mejor recompensa":     f"{best_val:.2f}  (episodio {best_ep})",
        "Peor recompensa":      f"{min(rewards):.2f}",
        "Promedio global":      f"{np.mean(rewards):.2f}",
        f"Promedio últimos {last_n} ep": f"{np.mean(rewards[-last_n:]):.2f}",
        "Episodios con ≥ 200":  f"{sum(r >= 200 for r in rewards)}  "
                                f"({100*sum(r>=200 for r in rewards)/len(rewards):.1f}%)",
        "Desv. estándar":       f"{np.std(rewards):.2f}",
    }

    y = 0.92
    ax2.text(0.1, y, "📊 Estadísticas de entrenamiento", fontsize=12,
             fontweight="bold", transform=ax2.transAxes)
    y -= 0.12
    for key, val in stats.items():
        ax2.text(0.1, y, f"• {key}:", fontsize=10, transform=ax2.transAxes,
                 fontweight="semibold", color="#333333")
        ax2.text(0.62, y, val, fontsize=10, transform=ax2.transAxes, color=color)
        y -= 0.10

    # verdict
    verdict_y = y - 0.05
    avg_last = np.mean(rewards[-last_n:])
    if avg_last >= 200:
        verdict = "✅ ¡Ambiente RESUELTO!"
        vc = "green"
    elif avg_last >= 100:
        verdict = "🟡 Aprendizaje parcial"
        vc = "goldenrod"
    else:
        verdict = "🔴 Necesita más entrenamiento"
        vc = "crimson"
    ax2.text(0.1, verdict_y, verdict, fontsize=11, fontweight="bold",
             transform=ax2.transAxes, color=vc)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Gráfica guardada: {filename}")
    return best_val, best_ep


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ENV_ID = "LunarLander-v3"
    OUT    = Path("resultados")
    OUT.mkdir(exist_ok=True)

    # ── Q-LEARNING ────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  ENTRENANDO Q-LEARNING")
    print("═"*60)

    ql = QLearningAgent(
        ENV_ID,
        n_bins=10,
        lr=0.15,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.9995,
    )
    ql_rewards = ql.train(total_episodes=20_000, log_interval=1000)

    best_ql, best_ql_ep = plot_results(
        ql_rewards,
        title=f"Q-Learning — LunarLander-v3  ({len(ql_rewards)} episodios)",
        color="#1f77b4",
        filename=str(OUT / "qlearning_resultados.png"),
        window=200,
    )
    print(f"\n🏆 Mejor resultado Q-Learning: {best_ql:.2f} en episodio {best_ql_ep}")

    # ── DQN ───────────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  ENTRENANDO DQN")
    print("═"*60)

    dqn = DQNAgent(
        ENV_ID,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        batch_size=64,
        buffer_capacity=100_000,
        target_update_freq=10,
        hidden=128,
    )
    dqn_rewards = dqn.train(total_episodes=600, log_interval=50)

    best_dqn, best_dqn_ep = plot_results(
        dqn_rewards,
        title=f"DQN — LunarLander-v3  ({len(dqn_rewards)} episodios)",
        color="#d62728",
        filename=str(OUT / "dqn_resultados.png"),
        window=50,
    )
    print(f"\n🏆 Mejor resultado DQN: {best_dqn:.2f} en episodio {best_dqn_ep}")

    # ── COMPARACIÓN ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(smooth(ql_rewards, 200), color="#1f77b4", linewidth=2, label="Q-Learning (media móvil 200 ep)")
    # Escalar DQN para comparación visual
    ax.plot(
        [i * len(ql_rewards) / len(dqn_rewards) for i in range(len(dqn_rewards))],
        smooth(dqn_rewards, 50), color="#d62728", linewidth=2, label="DQN (media móvil 50 ep)"
    )
    ax.axhline(y=200, color="green", linestyle="--", linewidth=1.2, alpha=0.7, label="Umbral de solución")
    ax.set_xlabel("Episodio (Q-Learning normalizado)")
    ax.set_ylabel("Recompensa promedio")
    ax.set_title("Comparación Q-Learning vs DQN — LunarLander-v3")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(OUT / "comparacion.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Comparación guardada: {OUT / 'comparacion.png'}")

    print("\n✅ Todo listo. Revisa la carpeta 'resultados/'")
