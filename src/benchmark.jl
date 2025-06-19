using TensorBoardLogger
using Logging
using JSON
using DotEnv
using Base.Threads
using BenchmarkTools
using Profile
using Statistics
using PyCall
using LsqFit
using CSV
using Plots

include("agents.jl")
include("utils.jl")
include("pyagents.jl")
torch = pyimport("torch")
include("reward.jl")


DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
hparam_path = ENV["hparam_path"]

config = JSON.parsefile(hparam_path)
config = parse_hparams(config)
leaders = Dict(
  i => torch.compile(SoftActorCritic(Dict(config)))
  for i in 1:config[:n_leaders]
)

model = initialize_model_only_leaders(; leaders=leaders, train_flag=false, config...)
# adata = [(:pos, x -> x), (:orientation, x -> x), (:prev_reward, mean), (:prev_reward, std)]
adata = [:pos, :orientation, :prev_reward, :prev_obs]
mdata = [model_polar_order]

log_path = experiments_path * "juliaagents/leaders/" * config[:reward_type] * "/" * config[:reward_subtype] * "/1/"
# adf, mdf = run!(model, 1e2*config[:act_frequency]; adata, mdata, when=config[:act_frequency])

agent_size = calculate_agent_size(config[:sigma], config[:env_size])
_, _, abm_obs = abmvideo(
  log_path * "ABM-test.mp4", model;
  adata=adata, mdata=mdata, when=config[:act_frequency],
  agent_marker=:circle, agent_color=agent_color, agent_size=agent_size,
  dt=config[:act_frequency], framerate=config[:frame_rate], frames=100,
  title="Active Brownian Dynamics",
)


CSV.write(log_path * "test_data.csv", abm_obs.adf)
CSV.write(log_path * "test_metrics.csv", abm_obs.mdf)

