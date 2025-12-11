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

config_path = configs_dir * "harmonic_cos_exp" * ".json"
config = JSON.parsefile(config_path, dicttype=OrderedDict)
config["reward_type"] = "moment_of_inertia"
config["reward_subtype"] = "harmonic_cos_lorentz"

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
  config.batch_size * config.act_frequency;
)

function profile(model, config, adata)
  @warn "Starting Profiled Run"
  Profile.init(n=10^8, delay=0.001)  # Larger buffer (100M samples)
  @profile run!(
    model,
    300 * config.act_frequency;
    adata=adata, when=config.act_frequency,
  )
  # Profile.print(format=:tree, sortedby=:count, maxdepth=10)
  try
    io = IOBuffer()
    Profile.print(io, data, lidict; 
        noisefloor=2.0,  
        format=:flat, 
        sortedby=:count, 
        maxdepth=20
    )
    output = String(take!(io))
    write("output/profile_output.txt", output)
  catch e
    Profile.print(
      format=:tree, sortedby=:count, maxdepth=20
    )
  end
  Profile.clear()
end

profile(model, config, adata)

# @benchmark run!(
#     model,
#     config.n_steps] * config.act_frequency];
#     adata=adata, when=config.act_frequency],
#   )
# reset!(model)