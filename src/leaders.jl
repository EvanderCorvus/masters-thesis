using JSON
using TensorBoardLogger
using CairoMakie
using PyCall
torch = pyimport("torch")
using Logging
using ProgressMeter
using BenchmarkTools
using DotEnv
using CSV
using DataFrames

include("agents.jl")
include("pyagents.jl")
include("utils.jl")

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
configs_dir = ENV["configs_dir"]
args = parse_commandline()
@assert !isnothing(args["reward_subtype"])

config_path = configs_dir * string(args["reward_subtype"]) * ".json"
config = JSON.parsefile(config_path)
config = parse_hparams(config)

config["reward_type"] = args["reward_type"]
config["reward_subtype"] = args["reward_subtype"]

log_path = experiments_path * "leaders/" * config[:reward_type]*"/"
if !isdir(log_path)
  mkdir(log_path)
end
log_path = log_path * string(config[:reward_subtype]) * "/"
if !isdir(log_path)
  mkdir(log_path)
end
exp_id = count_directories(log_path) + 1
log_path = log_path * string(exp_id) * "/"
mkdir(log_path)
mkdir(log_path * "agents")

open(log_path * "config.json", "w") do f
  JSON.print(f, config, 2)
end

logger = TBLogger(log_path, tb_append)
global_logger(logger)

if !config[:load_model]
  leaders = Dict(
    i => torch.compile(SoftActorCritic(Dict(config)))
    for i in 1:config[:n_leaders]
  )
  else
    load_path = experiments_path * "leaders/" * config[:reward_type]*"/"*
      config[:reward_subtype] * "/" * string(config[:load_exp_id]) * "/agents/"
    leaders = Dict(
      i => torch.load(load_path * string(i) * ".pth")
      for i in 1:config[:n_leaders]
    )
end

model = initialize_model(; leaders=leaders, config...)
adata = [:prev_reward, :prev_obs]

@showprogress for i in 1:config[:n_episodes]
  adf, _ = run!(
    model,
    config[:n_steps] * config[:act_frequency];
    adata=adata, when=config[:act_frequency],
    # showprogress=true,
  )

  flag = i != 1
  CSV.write(log_path * "train_data.csv", adf; append=flag)
  
  reset!(model)
  for i in 1:config[:n_leaders]
    leaders[i].save(log_path * "agents", i)
  end
end

model = initialize_model(; leaders=leaders, train_flag=false, config...)
agent_size = calculate_agent_size(config[:sigma], config[:env_size])
adata = [:pos, :orientation, :prev_reward, :prev_obs]
mdata = [model_polar_order, compute_agent_performance]

adf, mdf = run!(
  model,
  config[:test_steps] * config[:act_frequency];
  adata=adata, mdata=mdata, when=config[:act_frequency],
  # showprogress=true,
)

# Extract each tuple element while preserving the nested list structure
mdf.theta = [getindex.(agent_list, 1) for agent_list in mdf.compute_agent_performance]
mdf.lambda1 = [getindex.(agent_list, 2) for agent_list in mdf.compute_agent_performance]
mdf.lambda2 = [getindex.(agent_list, 3) for agent_list in mdf.compute_agent_performance]

select!(mdf, Not(:compute_agent_performance))

CSV.write(log_path * "test_data.csv", adf)
CSV.write(log_path * "test_metrics.csv", mdf)

python_exe = ENV["python_exe"]
try
  out=read(`$python_exe /homes/physik/weinmann/juliaagents/src/plotting.py -r $(config[:reward_type]) -s $(config[:reward_subtype]) -e $exp_id`)
  println("Success")
catch e
  println("Error running plotting script: ", e)
end

close(logger)
println("Done plotting for $(config[:reward_type]) with subtype $(config[:reward_subtype]) in experiment $exp_id !")
