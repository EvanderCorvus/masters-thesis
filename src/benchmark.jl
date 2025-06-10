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
# leaders = Dict(
#   i => torch.compile(SoftActorCritic(Dict(config)))
#   for i in 1:config[:n_leaders]
# )

# model = initialize_model_only_leaders(; leaders=leaders, train_flag=false, config...)
# # adata = [(:pos, x -> x), (:orientation, x -> x), (:prev_reward, mean), (:prev_reward, std)]
# adata = [:pos, :orientation, :prev_reward, :prev_obs]
# mdata = [model_polar_order]
# adf, mdf = run!(model, 1e5; adata, mdata, when=100)

# exp_path = experiments_path * config[:reward_type] * "/" * config[:reward_subtype] * "/1/"
# CSV.write(exp_path * "test_data.csv", adf)
# CSV.write(exp_path * "test_metrics.csv", mdf)

function benchmark_model(config)
    model = initialize_model_only_followers(; config...)
    start_time = time()
    run!(model, 1e5)
    end_time = time()
    
    return end_time - start_time
end

env_spacing_range = [0.1, 0.2, 0.25, 0.5] .* config[:env_size]
env_spacing_range = round.(env_spacing_range, digits=1)
n_followers_range = [32, 64, 128, 256]
time = zeros(Float64, length(env_spacing_range), length(n_followers_range))

for (i, env_spacing) in enumerate(env_spacing_range), (j, n_followers) in enumerate(n_followers_range)
    config[:env_spacing] = env_spacing
    config[:n_followers] = n_followers
    time[i, j] = benchmark_model(config)
end

fig = heatmap(
    env_spacing_range,
    n_followers_range,
    time,
    xlabel="Environment Spacing",
    ylabel="Number of Followers",
    title="Benchmark Results",
    color=:viridis,
    clims=(0, maximum(time)),
    cbar_title="Time (s)",
    aspect_ratio=1,
)
savefig(fig, "benchmark_results.png")