# juliaagents — Multi-Agent RL for Active Brownian Particle Swarms

Multi-agent reinforcement learning for **Active Brownian Particle (ABP) swarms**. A Julia
agent-based simulation (via [`Agents.jl`](https://github.com/JuliaDynamics/Agents.jl)) is
coupled to **Soft Actor–Critic (SAC)** policies written in PyTorch and bridged through
[`PyCall`](https://github.com/JuliaPy/PyCall.jl). Each particle learns to control its
**orientation** and **speed** so that the swarm produces emergent collective motion —
rotation, elongation, arc formation — shaped entirely by the choice of reward function.

The physics (WCA pair repulsion, rotational diffusion, periodic boundaries) runs in Julia
for speed; the learning (actor/critic networks, prioritized replay, SAC updates) runs in
PyTorch on GPU when available.

---

## Table of Contents

- [Concept](#concept)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Environment setup](#environment-setup)
- [Configuration](#configuration)
- [Running experiments](#running-experiments)
- [Reward types and subtypes](#reward-types-and-subtypes)
- [Observation and action spaces](#observation-and-action-spaces)
- [The PyCall bridge](#the-pycall-bridge)
- [Curriculum learning](#curriculum-learning)
- [Outputs and logging](#outputs-and-logging)
- [Evaluation and plotting](#evaluation-and-plotting)
- [Benchmarking](#benchmarking)
- [Troubleshooting](#troubleshooting)

---

## Concept

An **Active Brownian Particle** is a self-propelled particle subject to rotational noise.
Here, a swarm of identical particles (the "leaders") each carries its own SAC policy. Every
few simulation steps a particle:

1. Observes its local neighborhood (crowdedness per angular sector + mean neighbor heading).
2. Chooses a new orientation and speed via its policy.
3. Receives a reward measuring how well the local configuration matches a target collective
   pattern (e.g. an elongated cluster, a rotating cluster, an arc of given curvature).
4. Stores the transition in a prioritized replay buffer and periodically updates its policy.

Between policy steps the Julia physics engine advances all particles under
**WCA (Weeks–Chandler–Andersen) pair repulsion**, **rotational diffusion**, and
**periodic boundary conditions**.

The emergent macroscopic behavior is an entirely a consequence of the reward function — the
same dynamics produce rotating clusters, elongated flocks, or curved arcs depending only on
the `-r`/`-s` flags.

---

## Architecture

### Julia side (`src/`)

| File | Role |
|---|---|
| `agents.jl` | `ABP` agent struct, `agent_step!`, `model_step!`, `initialize_model`, observation computation, WCA interaction, periodic-boundary displacement |
| `config.jl` | Immutable `Config` struct + mutable `Properties` model-state struct; `parse_cfg` derives dynamic parameters |
| `reward.jl` | All reward functions, dispatched by `reward_type`/`reward_subtype`; `generate_reward_func` maps subtype strings to Julia functions; circle fitting |
| `utils.jl` | Polar order, moment-of-inertia, analytic 2×2 eigensolver, CLI parser, directory counting, misc helpers |
| `pyagents.jl` | SAC actor/critic networks defined as inline Python strings (`py"""..."""`), re-imported via `pyimport("__main__")` |
| `pydata.jl` | Prioritized replay buffers (`SingleAgentPrioritizedReplayBuffer`, slice variants) — same inline-Python pattern |
| `leaders.jl` | `train()` + `main()`: episode loop, TensorBoard logging, CSV output, curriculum learning. **Primary entry point.** |
| `evaluate_metrics.jl` | Post-training sample-efficiency + joint-action divergence (symmetric KL) from saved CSVs and `.pth` files |
| `benchmark.jl` | Profiles/benchmarks the simulation loop |
| `followers.jl`, `test.jl`, `misc/` | Experimental / scratch variants |

### Python side (`src/plotting/`)

Standalone scripts that consume the CSVs produced by Julia:

| File | Role |
|---|---|
| `plot_statistics.py` | Per-experiment training/test statistics plots |
| `phase_diagrams_plotting.py` | Phase diagrams over swept parameters |
| `batch_param_scan_plots.py` | Aggregate plots across parameter scans |
| `video.py` | Renders ABM trajectory animations |
| `fig_style.py` | Shared thesis-ready matplotlib style constants (A4 sizing) |
| `utils.py` | Shared plotting helpers |

### Data flow

```
config JSON ──► parse_cfg ──► Config
                                │
                                ▼
       SoftActorCritic ×N (PyTorch, torch.compile)
                                │
                                ▼
        initialize_model ──► StandardABM (Agents.jl)
                                │
              ┌─────────────────┴──────────────────┐
              ▼                                     ▼
        agent_step!                           model_step!
   (observe → act → reward                (WCA forces + rotational
    → store → SAC update)                   noise → move_agent! →
                                            TensorBoard logging)
                                │
                                ▼
              Agents.run!  (episode loop, n_episodes)
                                │
                                ▼
        train_data.csv ┐
        test_data.csv  ├─► Python plotting scripts ─► figures / video
        test_metrics.csv ┘
        agents/*.pth (saved policies)
```

1. `leaders.jl` reads the config JSON, builds `SoftActorCritic` instances (Python),
   calls `initialize_model`, and runs the episode loop via `Agents.run!`.
2. Each `agent_step!`: computes observation → calls `agent.model.act(obs)` (Python) →
   applies action (orientation, speed) → computes reward → stores transition in the replay
   buffer → calls `agent.model.update(replay_buffer)` once the buffer is warm.
3. `model_step!`: applies WCA pair forces + rotational noise, advances positions with
   `move_agent!`, and logs metrics to TensorBoard.
4. After training, a test run collects `pos`, `orientation`, `prev_reward`, and per-agent
   eigenvalues, written to `test_data.csv` + `test_metrics.csv`, then plotting runs.

---

## Repository layout

```
juliaagents/
├── jobscript.sh              # Wrapper that sets DOTENV_PATH and launches leaders.jl
├── CLAUDE.md                 # Project guidance
├── results_source_mapping.csv# Maps (-r, -s, -o, -e) flag combos to source experiment IDs
├── .env                      # Local environment variables (gitignored)
├── src/
│   ├── leaders.jl            # Main training entry point
│   ├── agents.jl             # ABP agent + ABM stepping
│   ├── config.jl             # Config / Properties structs
│   ├── reward.jl             # Reward functions
│   ├── utils.jl              # Helpers + CLI parser
│   ├── pyagents.jl           # PyTorch SAC networks (inline Python)
│   ├── pydata.jl             # PyTorch replay buffers (inline Python)
│   ├── evaluate_metrics.jl   # Post-training evaluation
│   ├── benchmark.jl          # Simulation-loop benchmark
│   ├── configs/base.json     # Reference config
│   ├── plotting/             # Python plotting scripts
│   └── misc/                 # Experimental variants
└── .venv/                    # Python virtual environment (gitignored)
```

---

## Installation

### Prerequisites

- **Julia 1.11+** (developed on 1.11.6)
- **Python 3.12** (in a virtual environment under `.venv/`)
- A CUDA-capable GPU is optional but recommended (PyTorch falls back to CPU automatically).

### Python dependencies

Create and populate the virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch torchrl tensordict torchvision numpy \
            matplotlib seaborn pandas cmasher cmcrameri tqdm python-dotenv \
            ncps
```

Key Python packages:
- `torch`, `torchrl`, `tensordict` — SAC networks and prioritized replay
- `torchvision` — `MLP` building block for actor/critic
- `ncps` — Neural Circuit Policies (`CfC`, `LTC`, `AutoNCP`) for the optional recurrent variants
- `matplotlib`, `seaborn`, `cmasher`, `cmcrameri` — plotting

### Julia dependencies

`PyCall` must be configured to use the project's `.venv` interpreter:

```bash
export PYTHON="$(pwd)/.venv/bin/python3"
julia -e 'using Pkg; Pkg.add("PyCall"); Pkg.build("PyCall")'
```

Then install the remaining Julia packages:

```julia
using Pkg
Pkg.add([
    "Agents", "PyCall", "JSON", "TensorBoardLogger", "CairoMakie",
    "ProgressMeter", "BenchmarkTools", "DotEnv", "CSV", "DataFrames",
    "OrderedCollections", "NearestNeighbors", "StaticArrays", "LsqFit",
    "ArgParse",
])
```

> **Note:** there is currently no checked-in `Project.toml`/`Manifest.toml`. Consider
> running inside a dedicated Julia project environment (`julia --project=.`) and committing
> the manifest for reproducibility.

---

## Environment setup

The Julia code reads paths from a `.env` file. `DOTENV_PATH` must point at it before Julia
starts — `jobscript.sh` handles this automatically.

Required variables:

| Variable | Purpose |
|---|---|
| `exp_path` | Root directory where experiment results are saved |
| `tmp_path` | Scratch directory |
| `configs_dir` | Directory containing the JSON config files (filename = `<reward_subtype>.json`) |
| `python_exe` | Path to the Python executable (usually `.venv/bin/python3`) |

Example `.env`:

```dotenv
exp_path=/path/to/experiments/
tmp_path=/path/to/tmp/
configs_dir=/path/to/configs/
python_exe=/path/to/juliaagents/.venv/bin/python3
```

> Paths that are used as directory prefixes (e.g. `exp_path`, `configs_dir`) should end with
> a trailing slash, since the code concatenates strings directly.

---

## Configuration

Each experiment loads a JSON config from `configs_dir`, named `<reward_subtype>.json`
(e.g. `cosine.json`). `src/configs/base.json` is the reference config — copy and modify it.

`parse_cfg` (in `config.jl`) derives several dynamic parameters from the raw JSON:

- `rot_noise_std` = `sqrt(dt · characteristic_size · 2 · rotational_diffusion)`
- `act_frequency` = `ceil(relative_action_time_scale / (rotational_diffusion · dt))` — how
  many physics steps elapse between policy actions
- `interaction_range` = `2^(1/6) · sigma` — the WCA cutoff

### Selected config keys

| Key | Meaning |
|---|---|
| `n_leaders` | Number of leader agents |
| `reward_type` / `reward_subtype` | Reward family + specific function (overridden by `-r`/`-s`) |
| `reward_scale` | Reward multiplier |
| `vision_range` | Neighbor sensing radius |
| `env_size`, `env_spacing` | Periodic box size and spatial-hash spacing |
| `rotational_diffusion` | Rotational diffusion coefficient |
| `epsilon`, `sigma` | WCA energy scale and particle diameter |
| `dt`, `n_steps`, `n_episodes`, `test_steps` | Time step, steps/episode, episodes, test-run length |
| `buffer_size`, `batch_size`, `alpha`, `beta` | Prioritized replay buffer parameters |
| `obs_dim`, `num_vision_sectors`, `action_dim` | Observation/action dimensions |
| `act_scaling`, `act_offset` | Per-action scaling and offset (`[orientation, speed]`) |
| `learning_rate_actor/critic/entropy` | SAC learning rates |
| `hidden_dims_actor`, `hidden_dims_critic` | Network layer sizes |
| `grad_clip_actor`, `grad_clip_critic` | Gradient clipping |
| `future_discount_factor`, `polyak_tau`, `entropy_coeff` | SAC discount, target smoothing, temperature |
| `recurrent` | Use recurrent (LTC/CfC) actor/critic instead of MLP |
| `load_model`, `load_exp_id` | Resume from a saved experiment's policies |
| `curriculum_learning`, `start_n_leaders` | Enable agent-count curriculum (see below) |

---

## Running experiments

```bash
# Preferred entry point (sets DOTENV_PATH + PYTHON, runs with all threads)
./jobscript.sh -r <reward_type> -s <reward_subtype>

# Equivalent direct call
julia --threads auto src/leaders.jl -r <reward_type> -s <reward_subtype>
```

### CLI flags

All flags are optional and override the JSON config (except `-s`, which selects the config
file and is effectively required).

| Flag | Long form | Type | Meaning |
|---|---|---|---|
| `-r` | `--reward_type` | String | Reward family (`moment_of_inertia`, `rotation`, `curvature`) |
| `-s` | `--reward_subtype` | String | Specific reward function / config filename |
| `-e` | `--exp_id` | String | Experiment ID (auto-increments if omitted) |
| `-o` | `--output_dir` | String | Optional sub-directory grouping (e.g. for parameter scans) |
| `-v` | `--vision_range` | Float | Agent vision range |
| `-n` | `--n_leaders` | Int | Number of leader agents |
| `-d` | `--rotational_diffusion` | Float | Rotational diffusion coefficient |
| `-a` | `--relative_action_time_scale` | Float | Sets `act_frequency` |
| `-f` | `--ev_factor` | Float | Eigenvalue-ratio target (moment-of-inertia rewards) |
| `-c` | `--obs_space_scale` | Float | Observation scaling factor |
| `-q` | `--reward_scale` | Float | Reward scale |

Example — 16 agents, wider vision, custom experiment ID:

```bash
./jobscript.sh -r moment_of_inertia -s cosine -n 16 -v 0.8 -e my_run_01
```

---

## Reward types and subtypes

Three reward **types** (`-r`), each dispatched in `agent_step!` and computed in `reward.jl`:

- **`moment_of_inertia`** — rewards alignment of the agent's heading with the principal
  eigenvector of the local moment-of-inertia tensor (computed via an analytic 2×2
  eigensolver). Produces **elongated flocks**. Uses local eigenvalues `λ1, λ2` and the
  heading–eigenvector angle `phi`.
- **`rotation`** — rewards the cross product between heading and the direction to the local
  center of mass (a rotational order parameter). Produces **rotating clusters**.
- **`curvature`** — fits a circle to neighbor positions (`LsqFit`) and rewards matching a
  `desired_curvature`. Produces **arcs** of a target curvature.

Isolated agents (fewer than ~3 neighbors) receive a fixed penalty of `-0.5 · reward_scale`.

Each type supports many **subtypes** (`-s`), mapped in `generate_reward_func`. These compose
an angular term (`sin`, `cos`, `sin²`, `cos²`) with an eigenvalue-ratio shape factor
(exponential or Lorentzian), via sum, product, or harmonic mean. Available subtypes include:

```
sine            cosine           identity          asymmetry
harmonic_cos_exp   harmonic_sin_exp   harmonic_cos_lorentz   harmonic_sin_lorentz
sin_exp_prod    cos_exp_prod     sin2_exp_prod     cos2_exp_prod
sin_exp_sum     cos_exp_sum      curv_exp          curv_lorentz
sin_lorentz_sum cos_lorentz_sum  sin2_lorentz_sum  sin2_lorentz_prod
ev_ratio_lorentz   ev_ratio_exp  shifted_ev_ratio_lorentz
ev_ratio_expv2  ev_ratio_lorentzv2  sin_expv2_prod  sin_expv2_sum
sin_lorentzv2_sum  cos_expv2_prod   determinant    maxmin
cos_lambda1     sin_lambda1
```

The config file must be named after the subtype (e.g. `configs_dir/cosine.json`).

`results_source_mapping.csv` records which `(-r, -s, -o, -e)` flag combinations correspond
to previously generated result sets.

---

## Observation and action spaces

**Observation** (`obs_dim`), computed in `compute_observation`:
- `num_vision_sectors` **crowdedness** bins — for each neighbor within `vision_range`, a
  density-weighted inverse distance (`obs_space_scale · diameter / distance`) accumulated
  into the angular sector it falls in (under periodic boundaries).
- Optionally a **2D mean-orientation vector** appended when `obs_dim > num_vision_sectors`
  (the average of `exp(i·θ)` over the agent and its neighbors).

**Action** (`action_dim = 2`):
- `[orientation, speed]`, transformed by `act_scaling` and `act_offset`. With the reference
  config, orientation spans `±π` and speed is centered at `0.75 ± 0.25`.

During warm-up (before the replay buffer reaches `batch_size`), actions are random
(uniform orientation, unit speed) to seed exploration.

---

## The PyCall bridge

Python classes are defined inside `py"""..."""` string blocks and immediately re-imported:

```julia
SoftActorCritic = pyimport("__main__").SoftActorCritic
```

Consequences:
- Python classes **cannot be used before** their defining `.jl` file is `include`d.
- **Include order matters:** `pyagents.jl` and `pydata.jl` must be included before any code
  that instantiates `SoftActorCritic` or the replay buffers.

The SAC implementation (`pyagents.jl`) provides:
- `Critic` / `TwinCritic` (MLP with LayerNorm + LeakyReLU, He initialization)
- `RecurrentCritic` and recurrent actor variants using `ncps` (`LTC` + `AutoNCP`) when
  `recurrent: true`
- A `SoftActorCritic` policy exposing `.act(obs)`, `.update(replay_buffer)`, `.save(...)`,
  `.clone()`

Policies are wrapped with `torch.compile` for speed and run on CUDA when available.

Replay (`pydata.jl`) provides `SingleAgentPrioritizedReplayBuffer` (TorchRL
`PrioritizedReplayBuffer` + `LazyTensorStorage`) plus slice/sequence variants for the
recurrent setup, each with an `add_transition(...)` and `clone()` method.

---

## Curriculum learning

When `curriculum_learning: true`, training starts with `start_n_leaders` agents and
**doubles** the agent count at evenly spaced episode checkpoints until `n_leaders` is
reached. New agents **clone the weights and replay buffers** of existing agents
(`leader.clone()` + `replay_buffer.clone()`), so learned behavior is inherited rather than
restarted. Duplication episodes are computed as `floor((n_episodes/2/k)·i)` for
`k = log2(n_leaders / start_n_leaders)`.

---

## Outputs and logging

For each run, results are written under:

```
<exp_path>/<reward_type>/<reward_subtype>/[<output_dir>/]<exp_id>/
├── config.json          # The fully resolved config used for this run
├── train_data.csv       # Per-episode agent data (reward, observations) appended each episode
├── test_data.csv        # Final test run: pos, orientation, prev_reward, prev_obs
├── test_metrics.csv     # Polar order + per-agent (theta, lambda1, lambda2)
├── agents/              # Saved policies (<i>.pth per agent)
└── <TensorBoard event files>
```

TensorBoard scalars logged during training (in `model_step!`):
- `AvgReward/Train` and `AvgReward/Test`
- `AvgLoss/Actor`, `AvgLoss/Critic`
- `AvgEntropy/Entropy`, `AvgEntropy/Temperature`

View with:

```bash
tensorboard --logdir <exp_path>/<reward_type>/<reward_subtype>/
```

---

## Evaluation and plotting

Post-training evaluation (sample efficiency + joint-action divergence via symmetric KL):

```bash
julia src/evaluate_metrics.jl -r <reward_type> -s <reward_subtype> -e <exp_id>
```

Plotting runs **automatically** at the end of `leaders.jl`, but can also be invoked
standalone from `src/plotting/`:

```bash
source .venv/bin/activate
python src/plotting/plot_statistics.py        # training/test statistics
python src/plotting/phase_diagrams_plotting.py # phase diagrams
python src/plotting/batch_param_scan_plots.py  # parameter-scan aggregates
python src/plotting/video.py                   # trajectory animation
```

> **Note:** `leaders.jl` currently invokes the plotting script via a hard-coded absolute
> path (`/homes/physik/weinmann/juliaagents/src/plotting.py`). Update this path for your
> environment, or run the plotting scripts manually.

---

## Benchmarking

Profile the simulation loop:

```bash
julia --threads auto src/benchmark.jl
```

---

## Troubleshooting

- **`PyCall` uses the wrong Python / missing packages** — ensure `PYTHON` points at
  `.venv/bin/python3` and re-run `Pkg.build("PyCall")`. The `jobscript.sh` sets `PYTHON`,
  but `Pkg.build` must have been run with the same interpreter.
- **`KeyError` in `generate_reward_func`** — the `-s` subtype must be one of the keys in the
  `function_dict` map in `reward.jl`, and a matching `<subtype>.json` must exist in
  `configs_dir`.
- **`DOTENV_PATH` not set** — run via `jobscript.sh`, or export it manually before calling
  Julia directly.
- **CUDA out of memory** — reduce `batch_size`, `buffer_size`, or network `hidden_dims`,
  or run on CPU (PyTorch falls back automatically).
- **Include-order errors about undefined Python classes** — confirm `pyagents.jl` and
  `pydata.jl` are included before any instantiation (see [the PyCall bridge](#the-pycall-bridge)).
