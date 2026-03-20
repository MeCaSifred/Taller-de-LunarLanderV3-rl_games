# rl_games — Reinforcement Learning en LunarLander-v3

[![CI](https://github.com/emiliomunozai/rl_games/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/emiliomunozai/rl_games/actions/workflows/ci.yml)

Repositorio de aprendizaje práctico de Reinforcement Learning. Entrena, inspecciona y visualiza agentes RL en el entorno [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) usando dos algoritmos: **Q-Learning tabular** y **Deep Q-Network (DQN)**.

---

## Tabla de contenidos

1. [Entorno LunarLander-v3](#entorno-lunarlander-v3)
2. [Algoritmos implementados](#algoritmos-implementados)
3. [Diagramas de flujo](#diagramas-de-flujo)
4. [Experimentos y resultados](#experimentos-y-resultados)
5. [Mejores configuraciones encontradas](#mejores-configuraciones-encontradas)
6. [Conclusiones y análisis](#conclusiones-y-análisis)
7. [Instalación y uso](#instalación-y-uso)
8. [Estructura del proyecto](#estructura-del-proyecto)

---

## Entorno LunarLander-v3

El agente controla una nave que debe aterrizar suavemente sobre la plataforma ubicada entre dos banderas.

### Estado — 8 valores continuos

| Índice | Variable | Rango |
|--------|----------|-------|
| 0 | Posición horizontal (x) | -2.5 a 2.5 |
| 1 | Posición vertical (y) | -2.5 a 2.5 |
| 2 | Velocidad horizontal (vx) | -10 a 10 |
| 3 | Velocidad vertical (vy) | -10 a 10 |
| 4 | Ángulo (radianes) | -6.28 a 6.28 |
| 5 | Velocidad angular | -10 a 10 |
| 6 | Contacto pata izquierda | 0 o 1 |
| 7 | Contacto pata derecha | 0 o 1 |

### Acciones — 4 discretas

| Valor | Acción |
|-------|--------|
| 0 | No hacer nada |
| 1 | Motor orientación izquierdo (rotar derecha) |
| 2 | Motor principal (empuje hacia arriba) |
| 3 | Motor orientación derecho (rotar izquierda) |

### Recompensas

| Evento | Recompensa |
|--------|-----------|
| Acercarse a la plataforma | Positiva (proporcional) |
| Alejarse de la plataforma | Negativa |
| Crash | **-100** |
| Aterrizaje exitoso | **+100** |
| Contacto de cada pata con el suelo | **+10** |
| Motor principal activo (por frame) | **-0.3** |
| Motor lateral activo (por frame) | **-0.03** |

> El ambiente se considera **resuelto** con un promedio de **+200** en 100 episodios consecutivos.

---

## Algoritmos implementados

### Q-Learning tabular (`agents/qlearning.py`)

Aprende una **tabla Q** que mapea pares (estado, acción) a valores de recompensa esperada. Dado que LunarLander tiene estados continuos, el agente los **discretiza** dividiendo cada dimensión en `n_bins` intervalos. La tabla se actualiza con la ecuación de Bellman tras cada paso:

```
Q(s,a) ← Q(s,a) + α [ r + γ · max Q(s',a') − Q(s,a) ]
```

La política **ε-greedy** balancea exploración y explotación: al inicio ε=1.0 (acciones aleatorias) y decae multiplicativamente hasta ε=0.01 (casi siempre elige la mejor acción conocida).

### Deep Q-Network (`agents/dqn.py`)

Reemplaza la tabla por una **red neuronal** que recibe los 8 valores continuos directamente, sin discretizar. Arquitectura:

```
Linear(8 → 128) → ReLU → Linear(128 → 128) → ReLU → Linear(128 → 4)
```

Introduce dos mejoras sobre Q-Learning:

| Componente | Descripción | Beneficio |
|------------|-------------|-----------|
| **Experience Replay** | Buffer circular de 100k transiciones; samplea mini-batches aleatorios de 64 | Rompe correlaciones temporales, reutiliza experiencias |
| **Target Network** | Copia congelada de la red, sincronizada cada 10 episodios | Estabiliza el target de Bellman, evita divergencia |

> **Nota:** La clase `QNetwork` en el repositorio original estaba incompleta (`pass`). Se implementó con la arquitectura descrita incluyendo `super().__init__()` y `self.network = nn.Sequential(...)`.

---

## Diagramas de flujo

Los diagramas del proceso de entrenamiento de cada algoritmo están disponibles como archivos PDF en la raíz del repositorio. Fueron elaborados a mano como parte del análisis del proceso de aprendizaje.

| Algoritmo | Archivo |
|-----------|---------|
| Q-Learning | [`Diagrama_de_flujo_Q-learning.pdf`](./Diagrama_de_flujo_Q-learning.pdf) |
| DQN | [`Diagrama_de_flujo_DQN.pdf`](./Diagrama_de_flujo_DQN.pdf) |

Los diagramas ilustran paso a paso:
- **Q-Learning:** observación → discretización → política ε-greedy → ejecución → actualización de tabla Q → decaimiento de ε
- **DQN:** observación continua → política ε-greedy → ejecución → Experience Replay Buffer → cálculo de target con Q_target → backpropagation → sincronización de redes

---

## Experimentos y resultados

Los experimentos se realizaron con `train_and_plot.py` y `buscar_mejores_params.py`. Cada ejecución genera automáticamente:

- **Curva de aprendizaje** — recompensa por episodio + media móvil + mejor episodio marcado
- **Tabla de estadísticas** — mejor recompensa, promedio global, promedio últimos 100 ep, episodios ≥ 200 y veredicto final

Las capturas de pantalla del entrenamiento y del render visual se encuentran en las carpetas `Train_and_render_q-learning/` y `Train_and_render_dqn/`.

### Q-Learning — resumen de experimentos

Se probaron más de 15 configuraciones variando `n_bins` (10–15), `lr` (0.03–0.3), `epsilon_decay` (0.9995–0.99999) y cantidad de episodios (20k–250k):

| Config | Episodios | Best | Avg últimos 100 | Observación |
|--------|-----------|------|-----------------|-------------|
| bins=10, lr=0.15, decay=0.9995 | 20k | **316.73** ✅ | ~-110 | **Mejor pico histórico** |
| bins=10, lr=0.1, decay=0.9995 | 20k | 295.6 | -143 | — |
| bins=12, lr=0.1, decay=0.9998 | 20k | 309.5 | -161 | 128 ep ≥ 200 |
| bins=14, lr=0.1, decay=0.9999 | 20k | 283.0 | **-77** | Mejor Avg100 en 20k |
| bins=14, lr=0.1, decay=0.9995 | 250k | ~-39 pico | -110 | Exploración insuficiente |
| bins=12, lr=0.1, decay=0.99998 | 250k | -38 pico | -81 | Epsilon no convergió |
| bins=12, lr=0.15, decay=0.99997 | 150k | — | -76 | — |
| bins=10, lr=0.15, decay=0.99997 | 150k | — | -92 | — |

Las gráficas de cada experimento y las capturas del render se encuentran en `Train_and_render_q-learning/`.

### DQN — resumen de experimentos

Se probaron más de 8 configuraciones variando `lr` (1e-5–1e-3), `hidden` (128–256) y `epsilon_decay` (0.995–0.999):

| Config | Episodios | Best avg | Avg final | Observación |
|--------|-----------|----------|-----------|-------------|
| lr=1e-3, h=128, decay=0.995 | 2000 | 277 | ~270 | Inestable en algunos runs |
| lr=5e-4, h=128, decay=0.995 | 2000 | **289.89** ✅ | **~274** | **Ganadora** |
| lr=5e-4, h=128, decay=0.998 | 2000 | 289.97 | ~280 | Caída puntual a 230 |
| lr=5e-4, h=256, decay=0.998 | 2000 | ~286 | ~273 | Sin mejora vs h=128 |
| lr=1e-4, h=128, decay=0.995 | 2000 | 285 | ~270 | Caída a 153 |
| lr=1e-5, h=128, decay=0.995 | 2000 | 287 | ~272 | Aprendizaje demasiado lento |

Las gráficas de comparación y las capturas del render se encuentran en `Train_and_render_dqn/`.

---

## Mejores configuraciones encontradas

### Q-Learning

```python
n_bins: int = 10
lr: float = 0.15
gamma: float = 0.99
epsilon_start: float = 1.0
epsilon_end: float = 0.01
epsilon_decay: float = 0.9995
```

```bash
rlgames train qlearning --episodes 250000
```

| Métrica | Valor |
|---------|-------|
| **Mejor recompensa individual** | **316.73** (episodio 12,812) |
| Estados únicos visitados | ~9,842 |
| Epsilon al finalizar | 0.0100 |

### DQN

```python
lr: float = 5e-4
gamma: float = 0.99
epsilon_start: float = 1.0
epsilon_end: float = 0.01
epsilon_decay: float = 0.995
batch_size: int = 64
buffer_capacity: int = 100_000
target_update_freq: int = 10
hidden: int = 128
```

```bash
rlgames train dqn --episodes 3000
```

| Métrica | Valor |
|---------|-------|
| **Mejor recompensa promedio** | **289.89** |
| Promedio final (últimos 100 ep) | ~274 |
| Epsilon al finalizar | 0.0100 |
| Consistencia final | Nunca bajó de 253 en los últimos 500 episodios |

---

## Conclusiones y análisis

### Por qué estos parámetros son los mejores

#### Q-Learning

**`n_bins = 10` — Espacio manejable**
Con `n_bins=14` el espacio de estados teórico es `14⁶ × 2 × 2 ≈ 128 millones` de combinaciones. El agente solo visitó ~54,000 (menos del 0.05%), haciendo imposible aprender una política buena. Con `n_bins=10` el espacio es ~4 millones, más manejable, logrando un Best de **316** vs ~283 con bins=14. Más bins no siempre es mejor en Q-Learning tabular.

**`lr = 0.15` — Balance entre velocidad y estabilidad**
Con `lr=0.03` el Avg final fue -123 (aprende demasiado lento). Con `lr=0.3` el aprendizaje fue inestable (sobrescribe lo aprendido). Con `lr=0.15` se logra el mejor equilibrio: actualiza rápido sin destruir el conocimiento acumulado.

**`epsilon_decay = 0.9995` — Decaimiento adecuado para 20k episodios**
Con este valor ε llega a 0.01 alrededor del episodio 1,800, dejando ~18,200 episodios de explotación. Se probaron decays más lentos con 150k–250k episodios pero no superaron el resultado base: el espacio discretizado no tiene resolución suficiente para aprovechar más exploración.

**`gamma = 0.99` — Planificación a largo plazo**
La recompensa de aterrizar (+100) llega 100–500 pasos después. Con `γ=0.90` se descuenta a `0.90^100 ≈ 0.000026` (invisible para el agente). Con `γ=0.99` vale `0.99^100 ≈ 0.37`, suficiente para planificar el aterrizaje.

**Limitación estructural:** A pesar de todas las configuraciones probadas, el Avg100 nunca superó 0 consistentemente. La discretización del espacio continuo pierde información crítica de posición, velocidad y ángulo que un aterrizaje exitoso requiere con precisión.

#### DQN

**`lr = 5e-4` — Punto óptimo de velocidad de aprendizaje**
Con `lr=1e-3` el agente es inestable (caídas hasta Avg=-25). Con `lr=1e-4` y `1e-5` no converge bien en 2000 episodios. `5e-4` ofrece convergencia estable: actualiza lo suficiente para aprender rápido sin sobreajustarse a experiencias individuales.

**`hidden = 128` — Capacidad suficiente sin sobreajuste**
Con `hidden=256` la red necesita más datos para aprovechar su capacidad. En 2000 episodios, `hidden=128` converge más rápido y de forma más estable. Más neuronas no siempre significa mejor resultado con datos limitados.

**`epsilon_decay = 0.995` — Exploración calibrada para 2000 episodios**
Con este valor ε llega a 0.01 en el episodio ~900, dejando ~1100 episodios de explotación. `decay=0.998` resultó en mayor variabilidad. `0.995` es el punto óptimo: suficiente exploración para llenar el replay buffer con experiencias diversas, y suficiente explotación para consolidar la política.

**`target_update_freq = 10` — Estabilidad del target de Bellman**
Actualizar Q_target muy frecuentemente hace que el agente persiga un blanco móvil (divergencia). Muy raramente hace que aprenda lento con información desactualizada. Cada 10 episodios fue el balance correcto.

**`gamma = 0.99`** — Misma justificación que Q-Learning. Indispensable para valorar el aterrizaje exitoso que ocurre muchos pasos en el futuro.

### Comparación final Q-Learning vs DQN

| Aspecto | Q-Learning | DQN |
|---------|-----------|-----|
| **Mejor recompensa puntual** | **316.73** | 289.89 |
| **Consistencia (Avg100)** | Negativo (~-110) | Positivo (~+274) |
| **Ambiente resuelto (+200 consistente)** | No | Prácticamente sí |
| **Episodios necesarios** | 20,000 | **2,000 (10x menos)** |
| **Representación del estado** | Tabla discreta (~10k estados) | Red neuronal continua |
| **Escalabilidad** | No escala | Escala bien |

DQN es superior en todos los aspectos prácticos. Aunque Q-Learning logró un pico individual más alto (316 vs 289), DQN es **10x más eficiente** y **consistentemente resuelve el ambiente** con Avg ~274. La red neuronal captura las sutilezas del espacio continuo que la tabla discretizada no puede representar.

---

## Instalación y uso

### Setup con uv (recomendado)

```bash
git clone https://github.com/TU_USUARIO/rl_games.git
cd rl_games
uv sync
source .venv/Scripts/activate   # Windows Git Bash
source .venv/bin/activate        # Linux / macOS
```

### Setup alternativo con pip

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install swig
pip install gymnasium[box2d] torch numpy matplotlib
```

### Comandos disponibles

```bash
# Entrenar agentes
rlgames train qlearning --episodes 20000
rlgames train dqn --episodes 2000

# Simular episodios en terminal
rlgames sim qlearning --episodes 5
rlgames sim dqn --episodes 5

# Renderizar visualmente (ventana gráfica)
rlgames render qlearning --episodes 3
rlgames render dqn --episodes 3

# Ver info del agente guardado
rlgames load qlearning
rlgames load dqn

# Eliminar save y empezar desde cero
rlgames delete qlearning
rlgames delete dqn
```

### Scripts adicionales

```bash
# Entrenar mejor configuración y generar gráficas
python train_and_plot.py

# Búsqueda automática de mejores hiperparámetros
python buscar_mejores_params.py
```

---

## Estructura del proyecto

```
rl_games/
├── src/
│   └── rl_games/
│       ├── cli.py                          # Punto de entrada CLI
│       └── agents/
│           ├── qlearning.py                # Agente Q-Learning tabular
│           └── dqn.py                      # Agente DQN (PyTorch)
├── saves/
│   ├── qlearning_lunar.pkl                 # Modelo Q-Learning guardado
│   └── dqn_lunar.pt                        # Modelo DQN guardado
├── Train_and_render_q-learning/            # Capturas entrenamiento y render Q-Learning
├── Train_and_render_dqn/                   # Capturas entrenamiento y render DQN
├── resultados/                             # Gráficas de train_and_plot.py
│   ├── qlearning_resultados.png
│   ├── dqn_resultados.png
│   └── comparacion.png
├── resultados_busqueda/                    # Gráficas de buscar_mejores_params.py
│   ├── resumen_qlearning.png
│   ├── resumen_dqn.png
│   ├── MEJOR_qlearning.png
│   ├── MEJOR_dqn.png
│   └── reporte.txt
├── Diagrama_de_flujo_Q-learning.pdf        # Diagrama de flujo Q-Learning (manual)
├── Diagrama_de_flujo_DQN.pdf              # Diagrama de flujo DQN (manual)
├── train_and_plot.py                       # Entrena mejor config y grafica
├── buscar_mejores_params.py                # Búsqueda automática de hiperparámetros
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Referencias

- [Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- Mnih et al. (2015) — [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236)
- Watkins & Dayan (1992) — Q-Learning: Technical Note
