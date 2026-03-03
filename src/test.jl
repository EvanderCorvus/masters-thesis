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
using OrderedCollections


include("agents.jl")
include("pyagents.jl")
include("utils.jl")
include("config.jl")

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
args = parse_commandline()

exp_id = args["exp_id"]
# Build the base parts of the path that are always present
base_parts = (
  experiments_path,
  args["reward_type"],
  args["reward_subtype"],
)
# Try the full directory layout first; fall back to the shorter one on error
log_path = try
  joinpath(base_parts..., args["output_dir"], exp_id)
catch
  joinpath(base_parts..., string(exp_id))
end
config = JSON.parsefile(log_path*"/config.json", dicttype=OrderedDict)
cfg = parse_cfg(config)

logger = TBLogger(log_path, tb_append)
global_logger(logger)

leaders = Dict(
  i => torch.load(log_path*"/agents/agent_"*string(i) * ".pth")
  for i in 1:cfg.n_leaders
)

model = initialize_model(; leaders=leaders, train_flag=false, cfg=cfg)

adata = [:pos, :orientation, :prev_reward, :prev_obs]
mdata = [model_polar_order, compute_agent_performance]

adf, mdf = run!(
  model,
  cfg.test_steps * cfg.act_frequency;
  adata=adata, mdata=mdata, when=cfg.act_frequency,
  showprogress=true,
)
close(logger)

# Extract each tuple element while preserving the nested list structure
mdf.theta = [getindex.(agent_list, 1) for agent_list in mdf.compute_agent_performance]
mdf.lambda1 = [getindex.(agent_list, 2) for agent_list in mdf.compute_agent_performance]
mdf.lambda2 = [getindex.(agent_list, 3) for agent_list in mdf.compute_agent_performance]

select!(mdf, Not(:compute_agent_performance))

CSV.write(log_path * "/test_data.csv", adf)
CSV.write(log_path * "/test_metrics.csv", mdf)

python_exe = ENV["python_exe"]
cmd = `$python_exe /homes/physik/weinmann/juliaagents/src/plotting.py -r $(cfg.reward_type) -s $(cfg.reward_subtype) -e $exp_id`
try
  out = read(pipeline(cmd, stdout), String)
  println("Success")
catch e
  println("Error running plotting script: ", e)
end


println("Done plotting for $(cfg.reward_type]) with subtype $(cfg.reward_subtype) in experiment $exp_id !")
