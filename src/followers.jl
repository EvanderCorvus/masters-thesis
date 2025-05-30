using JSON
using CairoMakie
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
open(log_path*"config.json", "w") do f
        JSON.print(f, config, 2)
end

model = initialize_model_only_followers(; config...)
function agent_color(agent)
    return variant(agent) isa Leader ? "#e7421f" : "#247bea"
end
resolution = (800, 800)
agent_size = calculate_agent_size(
    config[:sigma], 
    config[:env_size], 
    resolution, 
    1.0
)
@info "Start Video"
abmvideo(
    log_path*"ABM.mp4", model;
    agent_marker = :circle,
    agent_color = agent_color,
    agent_size = agent_size,
    dt = config[:act_frequency],
    framerate = config[:frame_rate], frames = 5e1, 
    framerate = config[:frame_rate], frames = 2e2, 
    title = "Active Brownian Dynamics",
    resolution = resolution,
)
@info "Done"