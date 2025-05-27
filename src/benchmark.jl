using TensorBoardLogger
using Logging
using JSON
using DotEnv
using Base.Threads
using BenchmarkTools
using Profile
using Statistics
using PyCall

include("agents.jl")
include("utils.jl")
include("pyagents.jl")
torch = pyimport("torch")
# pushfirst!(pyimport("sys")."path", "/homes/physik/weinmann/juliaagents/src")
# pymodule = pyimport("models")

global_logger(ConsoleLogger(stderr, Logging.Warn))

function benchmark_function(
    func::Function,
    samples::Int,
    args...;
    kwargs...
    )
    b = @benchmarkable func(args...; kwargs...)
    result = run(b, samples=samples)
    display(result)
end

function profile_function(
    func::Function,
    max_depth::Int,
    args...;
    kwargs...
    )
    @profile begin
        func(args...; kwargs...)
    end
    Profile.print(maxdepth=max_depth)
    Profile.clear()
end

function mini_episode(model, n_steps::Int, action_frequency::Int)
    for _ in 1:n_steps*action_frequency
        step!(model)
    end
end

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
train_model = initialize_model(; leaders = leaders, config...)

# Evolve till batch size full
mini_episode(train_model, config[:batch_size], config[:act_frequency])

args = (train_model, 5, config[:act_frequency])

b = @benchmarkable mini_episode(args...)
result = run(b, samples=10)
display(result)

@profile begin
    mini_episode(args...)
end
Profile.print(maxdepth=10, groupby=:task)
Profile.clear()

# function perform_agent_train_step(
#     model,
#     config
#     )
#     agent = first(a for a in allagents(model) if variant(a) isa Leader)
#     model.step_count = config[:act_frequency]
#     agent.step_count = config[:batch_size]
#     agent_step!(agent, train_model)
# end

# b = @benchmarkable perform_agent_train_step(train_model, config)
# result = run(b, samples=10)
# display(result)
# @profile begin
#     perform_agent_train_step(train_model, config)
# end
# Profile.print(maxdepth=10)
# Profile.clear()
