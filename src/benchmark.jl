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

model = initialize_model_only_followers(; config...)
adata = [:pos, :orientation]
adf, mdf = run!(model, 5; adata)
println(adf)