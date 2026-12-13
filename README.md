# Tetris AI (NEAT + BFS Lookahead)

An autonomous Tetris agent written in Python using **Pygame** and **NEAT (NeuroEvolution of Augmenting Topologies)**. The AI discovers all legally reachable placements via **Breadth-First Search (BFS)** and evaluates **2-step lookahead** board states using an evolved feed-forward neural network.

---

## Key Features

- **Custom Tetris Engine (`src/engine.py`)**: Full `21 × 10` playfield with 7-bag piece randomization, rotation/collision handling, line-clear scoring, hold-piece mechanic, and a dark-mode Pygame HUD.
- **BFS Legal Move Search (`src/search.py`)**: Explores `(x, y, rotation)` states to find every reachable resting placement and the shortest action sequence without clipping through blocks.
- **Board Heuristic Evaluators (`src/heuristics.py`)**: Extracts 6 structural features from candidate board states:
  1. **Cumulative Score**
  2. **True Holes** (empty cells completely enclosed on all four sides)
  3. **Partial Holes** (covered cells with at least one open side)
  4. **Max Column Height**
  5. **Surface Bumpiness** ($\sum_{i=0}^{8} |h_i - h_{i+1}|$)
  6. **Cleared Lines**
- **2-Step Lookahead & Parallel Evolution (`src/agent.py`)**: Simulates current + next piece combinations to choose optimal moves, and trains populations across a live multi-board grid (`3 × 8`).
- **Unified CLI (`main.py`)**: Supports `watch`, `train`, and manual `play` modes from one entrypoint.

---

## Project Structure

```text
TetrisAI/
├── config/
│   └── neat_config.txt      # NEAT hyperparameters and topology
├── models/
│   └── best_genome.pkl      # Saved champion genome checkpoint
├── src/
│   ├── __init__.py
│   ├── engine.py            # Tetris rules, 7-bag queue, and Pygame renderer
│   ├── heuristics.py        # 6-feature board evaluation metrics
│   ├── search.py            # BFS reachable-placement solver
│   └── agent.py             # NEAT agent, 2-step lookahead, and parallel trainer
├── main.py                  # CLI entrypoint (watch / train / play)
└── requirements.txt
```

---

## Setup & Installation

```powershell
git clone <your-repo-url>
cd TetrisAI
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1. Watch the Trained AI Play
```powershell
python main.py --mode watch
```
Add `--fast` to skip step-by-step piece animation and place blocks directly:
```powershell
python main.py --mode watch --fast
```

### 2. Train a New NEAT Model
```powershell
python main.py --mode train
```
Optional flags:
- `--generations 50` — Stop after a fixed number of generations.
- `--headless` — Train without rendering the Pygame grid for higher throughput.

### 3. Play Manually
```powershell
python main.py --mode play
```
**Controls:**
- `←` / `→` — Move left / right
- `↓` — Soft drop
- `Space` — Hard drop
- `↑` / `Z` — Rotate clockwise / counter-clockwise
- `C` / `Shift` — Hold piece
