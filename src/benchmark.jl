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
follower_filter(a) = a isa Leader

model = initialize_model_only_leaders(; leaders=leaders, train_flag=false, config...)
# adata = [(:pos, x -> x), (:orientation, x -> x), (:prev_reward, mean), (:prev_reward, std)]
adata = [:pos, :orientation, :prev_reward, :prev_obs]
mdata = [model_polar_order]
adf, mdf = run!(model, 1e5; adata, mdata, when=100)

exp_path = experiments_path * config[:reward_type] * "/" * config[:reward_subtype] * "/1/"
CSV.write(exp_path * "test_data.csv", adf)
CSV.write(exp_path * "test_metrics.csv", mdf)




