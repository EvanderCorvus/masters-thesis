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
include("config.jl")

logger = SimpleLogger(stderr, Logging.Warn)
global_logger(logger)

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
configs_dir = ENV["configs_dir"]
args = parse_commandline()

config_path = configs_dir * "benchmark" * ".json"
config = JSON.parsefile(config_path, dicttype=OrderedDict)

leaders = Dict(
  i => torch.compile(SoftActorCritic(Dict(config)))
  for i in 1:config["n_leaders"]
)
config = parse_cfg(config)

model = initialize_model(; leaders=leaders, cfg=config, train_flag=false)
adata = [:prev_reward, :prev_obs]
@warn "Starting Compile Run"
run!(
  model,
  config.batch_size * config.act_frequency + 1;
)

function profile(model, config, adata)
  @warn "Starting Profiled Run"
  Profile.init(n=10^8, delay=0.001)  # Larger buffer (100M samples)
  @profile run!(
    model,
    300 * config.act_frequency;
    adata=adata, when=config.act_frequency,
  )  
  Profile.print(
    format=:tree, sortedby=:count, maxdepth=15, noisefloor = 2.0
  )

  Profile.clear()
end

function benchmark_run(model, config, adata)
  @warn "Starting Benchmark Run"
  # Profile.init(n=10^8, delay=0.001)  # Larger buffer (100M samples)
  b = @benchmarkable run!(
    model,
    300 * config.act_frequency;
    adata=adata, when=config.act_frequency,
  )  
  result = run(
    b,
    samples=100,
  )
  return result  
end


function time_run(model, config, adata)
  @warn "Starting Benchmark Run"
  # Profile.init(n=10^8, delay=0.001)  # Larger buffer (100M samples)
  @btime run!(
    model,
    100 * config.act_frequency;
    adata=adata, when=config.act_frequency,
  )  
end

function benchmark_model_step(config, leaders, train_flag)
  model = initialize_model(; leaders=leaders, cfg=config, train_flag=train_flag)
  # Compile Step
  model_step!(model)
  @warn "Starting Benchmark Run"
  benchmark = @benchmarkable model_step!(model)
  result = run(
    benchmark,
    samples=1000,
  )
  return result
end

function benchmark_agent_step(config, leaders, train_flag)
  model = initialize_model(; leaders=leaders, cfg=config, train_flag=train_flag)
  
  agent = model[1]
  # Compile Step
  model.step_count = config.act_frequency
  agent_step!(agent, model)

  @info "Starting Benchmark Run"
  model.step_count = config.act_frequency
  benchmark = @benchmarkable agent_step!(agent, model)

  benchmark = @benchmarkable run_agent()
  result = run(
    benchmark,
    samples=1000,
  )
  return result
end

# result1 = benchmark_model_step(config, leaders, false)
# println("Model Step Benchmark:")
# display(result1)

# result2 = benchmark_agent_step(config, leaders, false)
# println("Agent Step Benchmark:")
# display(result2)

time_run(model, config, adata)