println(ENV["JULIA_DEPOT_PATH"])

using JSON
using CairoMakie
using TensorBoardLogger
using Logging
using ProgressMeter
using BenchmarkTools
using DotEnv
include("agents.jl")
include("utils.jl")

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
hparam_path = ENV["hparam_path"]

config = JSON.parsefile(hparam_path)
config = parse_hparams(config)

log_path = experiments_path*"juliaagents/"*config[:reward_type]*"/"
if !isdir(log_path)
        mkdir(log_path)
end
exp_id = count_directories(log_path) + 1
log_path = log_path*string(exp_id)*"/"

mkdir(log_path)
mkdir(log_path*"agents")

leaders = Dict(
    i => SoftActorCritic(Dict(config))
    for i in 1:config[:n_leaders]
)
train_model = initialize_model(; leaders = leaders, config...)

logger = TBLogger(log_path, tb_append)
with_logger(logger) do
    for _ in 1:config[:n_episodes]
        @showprogress for _ in 1:config[:n_steps]*config[:act_frequency]
            step!(train_model)
        end
        reset!(train_model)
        for i in 1:config[:n_leaders]
            leaders[i].save(log_path*"agents", i)
        end
    end
end

model = initialize_model(; leaders = leaders, train_flag = false, config...)
function agent_color(agent)
    return variant(agent) isa Leader ? "#e7421f" : "#247bea"
end
with_logger(logger) do
    @btime abmvideo(
        log_path*"ABM.mp4", model;
        agent_marker = :circle,
        agent_color = agent_color,
        agent_size = 10,
        dt = config[:act_frequency],
        framerate = config[:frame_rate], frames = config[:test_steps],
        title = "Active Brownian Dynamics"
    )
end
close(logger)

