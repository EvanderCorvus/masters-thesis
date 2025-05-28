using JSON
using CairoMakie
using TensorBoardLogger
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

log_path = experiments_path*"juliaagents/follwers/"
if !isdir(log_path)
    mkdir(log_path)
end
exp_id = count_directories(log_path) + 1
log_path = log_path*string(exp_id)*"/"
mkdir(log_path)
model = initialize_model_only_followers(; config...)
function agent_color(agent)
    return variant(agent) isa Leader ? "#e7421f" : "#247bea"
end
@info "Start Video"

abmvideo(
    log_path*"ABM.mp4", model;
    agent_marker = :circle,
    agent_color = agent_color,
    agent_size = 10,
    dt = config[:act_frequency],
    framerate = config[:frame_rate], frames = 1e3, 
    title = "Active Brownian Dynamics"
)
@info "Done"