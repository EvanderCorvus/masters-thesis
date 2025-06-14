using JSON
using TensorBoardLogger
using CairoMakie
using PyCall
torch = pyimport("torch")
using Logging
using ProgressMeter
using BenchmarkTools
using DotEnv

include("agents.jl")
include("pyagents.jl")
include("utils.jl")

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
hparam_path = ENV["hparam_path"]

config = JSON.parsefile(hparam_path)
config = parse_hparams(config)

log_path = experiments_path * "juliaagents/leaders/" * config[:reward_type] * "/"
if !isdir(log_path)
  mkdir(log_path)
end
log_path = log_path * "multi-objective" * "/"
if !isdir(log_path)
  mkdir(log_path)
end
exp_id = count_directories(log_path) + 1
log_path = log_path * string(exp_id) * "/"
mkdir(log_path)
mkdir(log_path * "agents")

logger = TBLogger(log_path, tb_append)
global_logger(logger)

leaders = Dict(
  i => torch.compile(SoftActorCritic(Dict(config)))
  for i in 1:config[:n_leaders]
)
reward_func1 = "cosine"
reward_func2 = "ev_ratio_lorentz"
reward_func3 = "harmonic_cos_exp"

# Train for first reward function
config[:reward_subtype] = reward_func1
config[:reward_stage_1] = reward_func1
model = initialize_model_only_leaders(; leaders=leaders, config...)
for _ in 1:config[:n_episodes]
  @showprogress for _ in 1:config[:n_steps]*config[:act_frequency] ÷ 3
    step!(model)
  end
  reset!(model)
  for i in 1:config[:n_leaders]
    leaders[i].save(log_path * "agents", i)
  end
end

# Train for second reward function

config[:reward_subtype] = reward_func2
config[:reward_stage_2] = reward_func2
model = initialize_model_only_leaders(; leaders=leaders, config...)
for _ in 1:config[:n_episodes]
  @showprogress for _ in 1:config[:n_steps]*config[:act_frequency] ÷ 3
    step!(model)
  end
  reset!(model)
  for i in 1:config[:n_leaders]
    leaders[i].save(log_path * "agents", i)
  end
end

# Train for combined reward function

config[:reward_subtype] = reward_func3
config[:reward_stage_3] = reward_func3
model = initialize_model_only_leaders(; leaders=leaders, config...)
for _ in 1:config[:n_episodes]
  @showprogress for _ in 1:config[:n_steps]*config[:act_frequency] ÷ 3
    step!(model)
  end
  reset!(model)
  for i in 1:config[:n_leaders]
    leaders[i].save(log_path * "agents", i)
  end
end

# Test the trained agents
model = initialize_model_only_leaders(; leaders=leaders, train_flag=false, config...)
agent_size = calculate_agent_size(config[:sigma], config[:env_size])

abmvideo(
  log_path * "ABM.mp4", model;
  agent_marker=:circle,
  agent_color=agent_color,
  agent_size=agent_size,
  dt=config[:act_frequency],
  framerate=config[:frame_rate], frames=config[:test_steps],
  title="Active Brownian Dynamics",
)
close(logger)

open(log_path * "config.json", "w") do f
  JSON.print(f, config, 2)
end

println("Done")


