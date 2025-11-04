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
args = parse_commandline()

exp_id = args["exp_id"]
log_path = joinpath(experiments_path,"leaders", args["reward_type"], args["reward_subtype"], exp_id)
config = JSON.parsefile(log_path*"/config.json")
config = Dict(Symbol(k) => v for (k, v) in config)
logger = TBLogger(log_path, tb_append)
global_logger(logger)

leaders = Dict(
  i => torch.load(log_path*"/agents/agent_"*string(i) * ".pth")
  for i in 1:config[:n_leaders]
)

model = initialize_model(; leaders=leaders, train_flag=false, config...)
agent_size = calculate_agent_size(config[:sigma], config[:env_size])
adata = [:pos, :orientation, :prev_reward, :prev_obs]
mdata = [model_polar_order, compute_agent_performance]

adf, mdf = run!(
  model,
  config[:test_steps] * config[:act_frequency];
  adata=adata, mdata=mdata, when=config[:act_frequency],
  showprogress=true,
)

# Extract each tuple element while preserving the nested list structure
mdf.theta = [getindex.(agent_list, 1) for agent_list in mdf.compute_agent_performance]
mdf.lambda1 = [getindex.(agent_list, 2) for agent_list in mdf.compute_agent_performance]
mdf.lambda2 = [getindex.(agent_list, 3) for agent_list in mdf.compute_agent_performance]

select!(mdf, Not(:compute_agent_performance))

CSV.write(log_path * "/test_data.csv", adf)
CSV.write(log_path * "/test_metrics.csv", mdf)

python_exe = ENV["python_exe"]
try
  out=read(`$python_exe /homes/physik/weinmann/juliaagents/src/plotting.py -r $(config[:reward_type]) -s $(config[:reward_subtype]) -e $exp_id`)
  println("Success")
catch e
  println("Error running plotting script: ", e)
end

close(logger)
println("Done plotting for $(config[:reward_type]) with subtype $(config[:reward_subtype]) in experiment $exp_id !")
