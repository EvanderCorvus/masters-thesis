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
include("config.jl")

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
configs_dir = ENV["configs_dir"]
args = parse_commandline()
@assert !isnothing(args["reward_subtype"])

config_path = configs_dir * string(args["reward_subtype"]) * ".json"
config = JSON.parsefile(config_path)
config["reward_type"] = args["reward_type"]
config["reward_subtype"] = args["reward_subtype"]

cfg = parse_cfg(config)

log_path = experiments_path * "leaders/" * cfg.reward_type*"/"
if !isdir(log_path)
  mkdir(log_path)
end
log_path = log_path * string(cfg.reward_subtype) * "/"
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

# CURRICULUM STEP
use_curriculum = get(config, "curriculum_learning", false)
@info "Curriculum Learning Enabled: $(use_curriculum)"
start_n_leaders = get(config, "start_n_leaders", 8)

# Set the initial number of agents based on curriculum learning setting
global current_n_leaders::Int = use_curriculum ? start_n_leaders : cfg.n_leaders

logger = TBLogger(log_path, tb_append)
global_logger(logger)

if !cfg.load_model
  leaders::Dict{Int, PyObject} = Dict(
    i => torch.compile(SoftActorCritic(Dict(config)))
    for i in 1:current_n_leaders
  )
  else
    load_path = experiments_path * "leaders/" * cfg.reward_type*"/"*
      cfg.reward_subtype * "/" * string(cfg.load_exp_id) * "/agents/"
    leaders = Dict(
      i => torch.load(load_path * string(i) * ".pth")
      for i in 1:current_n_leaders
    )
end

model = initialize_model(; leaders=leaders, cfg=cfg)
adata = [:prev_reward, :prev_obs]
k = round(Int, log2(cfg.n_leaders / start_n_leaders))
duplication_episodes = [floor(Int, (cfg.n_episodes/2/k) * i) for i in 1:k]

@showprogress for episode_id in 1:cfg.n_episodes
  adf, _ = run!(
    model,
    cfg.n_steps * cfg.act_frequency;
    adata=adata, when=cfg.act_frequency,
    # showprogress=true,
  )
  CSV.write(log_path * "train_data.csv", adf; append=episode_id != 1)
  
  reset!(model)
  for (i, leader) in pairs(leaders)
    leader.save(log_path * "agents", i)
  end

  # Double the number of agents until we reach the original target
  if use_curriculum && episode_id in duplication_episodes
    next_n_leaders = min(current_n_leaders * 2, cfg.n_leaders)
    for i in (current_n_leaders+1):next_n_leaders
      source_idx = ((i-1) % current_n_leaders) + 1
      # Clone the agent (and hope the updating and all that is in-place)
      leaders[i] = leaders[source_idx].clone()
      add_agent!(
        ABP,
        model;
        diameter=cfg.sigma,
        vel=zeros(Float64, 2),
        vision_range=cfg.vision_range,
        model=leaders[i],
        replay_buffer=model[source_idx].replay_buffer.clone(), # model[source_idx] is the agent in the ABM
        prev_obs=zeros(Float64, cfg.obs_dim),
        prev_action=zeros(Float64, cfg.action_dim),
        act_frequency=cfg.act_frequency,
        batch_size=cfg.batch_size,
    )
    end
    # Update current_n_leaders and config for next episode
    global current_n_leaders::Int = next_n_leaders
    # cfg.n_leaders = current_n_leaders
  end
end

model = initialize_model(; leaders=leaders, train_flag=false, cfg=cfg)
agent_size = calculate_agent_size(cfg.sigma, cfg.env_size)
adata = [:pos, :orientation, :prev_reward, :prev_obs]
mdata = [model_polar_order, compute_agent_performance]

adf, mdf = run!(
  model,
  cfg.test_steps * cfg.act_frequency;
  adata=adata, mdata=mdata, when=cfg.act_frequency,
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
  out=read(`$python_exe /homes/physik/weinmann/juliaagents/src/plotting.py -r $(cfg.reward_type) -s $(cfg.reward_subtype) -e $exp_id`)
  println("Success")
catch e
  println("Error running plotting script: ", e)
end

close(logger)
println("Done plotting for $(cfg.reward_type) with subtype $(cfg.reward_subtype) in experiment $exp_id !")
