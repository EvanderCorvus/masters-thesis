# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

Multi-agent reinforcement learning for Active Brownian Particle (ABP) swarms. Julia runs the ABM simulation (via `Agents.jl`) while PyTorch policies (Soft Actor-Critic) are bridged through `PyCall`. Agents learn to control their orientation and speed to produce emergent collective motion (rotation, elongation, etc.) shaped by the reward function.

## Running experiments

```bash
# Main training — preferred entry point
./jobscript.sh -r <reward_type> -s <reward_subtype>

# Equivalent direct call
julia --threads auto src/leaders.jl -r <reward_type> -s <reward_subtype>
```

Common CLI flags (all optional, override config JSON):
- `-e <id>` — experiment ID (auto-increments if omitted)
- `-n <int>` — number of leader agents
- `-v <float>` — vision range
- `-d <float>` — rotational diffusion

Other scripts:
```bash
julia src/benchmark.jl                  # profile/benchmark the simulation loop
julia src/evaluate_metrics.jl -r <type> -s <subtype> -e <id>  # post-training eval
```

Python plotting is called automatically at the end of `leaders.jl`, but can be run standalone from `src/plotting/`.

## Environment setup

Copy `.env.example` (or edit `.env`) — the following variables are required:

| Variable | Purpose |
|---|---|
| `exp_path` | Root directory where experiment results are saved |
| `tmp_path` | Scratch directory |
| `configs_dir` | Directory containing JSON config files |
| `python_exe` | Path to the Python executable (usually `.venv/bin/python3`) |

`DOTENV_PATH` must be set to the `.env` file path before running Julia. `jobscript.sh` handles this automatically.

Python dependencies live in `.venv/`. Install with `pip install -r requirements.txt` (or equivalent) inside the venv before first run.

## Config system

Each experiment loads a JSON config from `configs_dir`. The config filename is `<reward_subtype>.json` (e.g. `cosine.json`). `src/config.jl` defines the `Config` struct and `parse_cfg` which derives dynamic parameters (`rot_noise_std`, `act_frequency`, `interaction_range`) from the raw JSON.

`src/configs/base.json` is the reference config — copy and modify it for new experiments.

## Architecture

### Julia side (`src/`)

| File | Role |
|---|---|
| `agents.jl` | `ABP` agent struct, `agent_step!`, `model_step!`, `initialize_model`, observation computation, WCA interaction |
| `config.jl` | `Config` (immutable) + `Properties` (mutable model state) structs |
| `reward.jl` | All reward functions dispatched by `reward_type`/`reward_subtype`; `generate_reward_func` maps subtype strings to Julia functions |
| `utils.jl` | Polar order, moment-of-inertia, analytic 2×2 eigensolver, CLI parser, misc helpers |
| `pyagents.jl` | SAC actor/critic networks defined as inline Python strings via `py"""..."""`, then imported back with `pyimport("__main__")` |
| `pydata.jl` | Replay buffers (`SingleAgentPrioritizedReplayBuffer`, slice variants) — same inline pattern |
| `leaders.jl` | `train()` + `main()`: episode loop, logging (TensorBoard), CSV output, curriculum learning |
| `evaluate_metrics.jl` | Sample efficiency + joint action divergence (symmetric KL) from saved CSVs and `.pth` files |

### Python side (`src/plotting/`)

Standalone plotting scripts that consume the CSVs produced by Julia.

### Data flow

1. `leaders.jl` reads config JSON → constructs `SoftActorCritic` instances (Python) → calls `initialize_model` → runs episode loop via `Agents.run!`
2. Each `agent_step!` call: computes observation (crowdedness per vision sector + mean orientation vector) → calls `agent.model.act(obs)` (Python) → applies action (orientation, speed) → computes reward → stores transition in replay buffer → calls `agent.model.update(replay_buffer)` once buffer is full
3. `model_step!` applies WCA pair forces + rotational noise, advances positions with `move_agent!`, and logs metrics to TensorBoard
4. After training, test run collects `pos`, `orientation`, `prev_reward`, per-agent eigenvalues → written to `test_data.csv` + `test_metrics.csv`

### PyCall bridge pattern

Python classes are defined in `py"""..."""` blocks and immediately re-imported:
```julia
SoftActorCritic = pyimport("__main__").SoftActorCritic
```
This means Python classes cannot be used before their defining `.jl` file is `include`d. Include order matters: `pyagents.jl` and `pydata.jl` must come before any code that instantiates those classes.

### Reward types

- `curvature` — agents try to form arcs of a target curvature (circle fit on neighbor positions)
- `moment_of_inertia` — agents align so their local moment-of-inertia eigenvector matches their heading (produces elongated flocks)
- `rotation` — agents maximize the cross product between heading and center-of-mass direction (produces rotating clusters)

Each reward type supports multiple subtypes (e.g. `cosine`, `sine`, `harmonic_cos_exp`) selected by the `-s` flag and mapped in `generate_reward_func`.

### Observation space

Agents observe:
- `num_vision_sectors` crowdedness bins (density-weighted inverse distance per angular sector)
- Optionally a 2D mean-orientation vector appended (`obs_dim > num_vision_sectors`)

### Curriculum learning

When `curriculum_learning: true` in config, training starts with `start_n_leaders` agents and doubles the count at evenly-spaced episode checkpoints until `n_leaders` is reached. New agents clone weights and replay buffers from existing ones.
