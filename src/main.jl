using JSON
using CairoMakie
using TensorBoardLogger
using Logging
using ProgressMeter
using BenchmarkTools
include("agents.jl")
include("utils.jl")

logger = TBLogger(".tmp/")
config = JSON.parsefile("src/config.json")
config = parse_hparams(config)
leaders = Dict(
    i => SoftActorCritic(Dict(config))
    for i in 1:config[:n_leaders]
)
train_model = initialize_model(; leaders = leaders, config...)

with_logger(logger) do
    for _ in 1:config[:n_episodes]
        @showprogress for _ in 1:config[:n_steps]*config[:act_frequency]
            step!(train_model)
        end
        reset!(train_model)
    end
end

model = initialize_model(; leaders = leaders, train_flag = false, config...)
function agent_color(agent)
    return variant(agent) isa Leader ? "#e7421f" : "#247bea"
end
# fig ,_ = abmplot(
#     model;
#     agent_marker = :circle,
#     agent_color = agent_color,
#     agent_size = 10,
# )
# fig
with_logger(logger) do
    @btime abmvideo(
        "ABM.mp4", model;
        agent_marker = :circle,
        agent_color = agent_color,
        agent_size = 10,
        dt = config[:act_frequency],
        framerate = config[:frame_rate], frames = config[:test_steps],
        title = "Active Brownian Dynamics"
    )
end
close(logger)
# p = ABP(Leader(; 
#     id=1, 
#     pos = random_position(model),
#     vel= zeros(Float64, 2),
#     diameter = 0.5,)
# )
