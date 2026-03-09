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

function train(
  leaders::Dict{Int, PyObject},
  cfg::Config,
  logging::Bool=true,
  log_path::String="",
  curriculum_learning::Bool=false,
)
  model = initialize_model(; leaders=leaders, cfg=cfg)
  adata = [:prev_reward, :prev_obs]
  if curriculum_learning
    current_n_leaders = length(leaders)
    k = round(Int, log2(cfg.n_leaders / current_n_leaders))
    duplication_episodes = [floor(Int, (cfg.n_episodes/2/k) * i) for i in 1:k]
  end
  
  @showprogress for episode_id in 1:cfg.n_episodes
    adf, _ = run!(
      model,
      cfg.n_steps * cfg.act_frequency;
      adata=adata, when=cfg.act_frequency,
      # showprogress=true,
    )
    reset!(model)
    if logging
      CSV.write(log_path * "train_data.csv", adf; append=episode_id != 1)
      for (i, leader) in pairs(leaders)
        leader.save(log_path * "agents", i)
      end
    end

    # Free memory and trigger garbage collection
    adf = nothing
    GC.gc()

    # Double the number of agents until we reach the original target
    if curriculum_learning && episode_id in duplication_episodes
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
      current_n_leaders = next_n_leaders
    end
  end
end

function main()

  DotEnv.load!(ENV["DOTENV_PATH"])
  experiments_path = ENV["exp_path"]
  tmp_path = ENV["tmp_path"]
  configs_dir = ENV["configs_dir"]
  args = parse_commandline()
  @assert !isnothing(args["reward_subtype"])

  config_path = configs_dir * string(args["reward_subtype"]) * ".json"
  config = JSON.parsefile(config_path, dicttype=OrderedDict)

  config["reward_type"] = args["reward_type"]
  config["reward_subtype"] = args["reward_subtype"]

  # Overwrite configuration with inputted values
  for key in keys(args)
    if haskey(config, key) && !isnothing(args[key])
      config[key] = args[key]
    end
  end

  cfg = parse_cfg(config)

  log_path = experiments_path * cfg.reward_type*"/"
  if !isdir(log_path)
    try
      mkdir(log_path)
    catch
    end
  end
  log_path = log_path * string(cfg.reward_subtype) * "/"
  if !isdir(log_path)
    try
      mkdir(log_path)
    catch
    end
  end
  if !isnothing(args["exp_id"])
    exp_id = args["exp_id"]
  else
    exp_id = count_directories(log_path) + 1
  end
  if !isnothing(args["output_dir"])
    log_path = log_path * args["output_dir"]*"/"
    if !isdir(log_path)
      try
        mkdir(log_path)
      catch
      end
    end
  end

  log_path = log_path * string(exp_id) * "/"
  try
    mkdir(log_path)
  catch
  end
  try
    mkdir(log_path * "agents")
  catch
  end

  open(log_path * "config.json", "w") do f
    JSON.print(f, config, 4)
  end

  # CURRICULUM STEP
  curriculum_learning = get(config, "curriculum_learning", false)
  @info "Curriculum Learning Enabled: $(curriculum_learning)"
  start_n_leaders = get(config, "start_n_leaders", 8)

  # Set the initial number of agents based on curriculum learning setting
  current_n_leaders::Int = curriculum_learning ? start_n_leaders : cfg.n_leaders

  logger = TBLogger(log_path, tb_append)
  global_logger(logger)

  if !cfg.load_model
    leaders::Dict{Int, PyObject} = Dict(
      i => torch.compile(SoftActorCritic(Dict(config)))
      for i in 1:current_n_leaders
    )
    else
      load_path = experiments_path * cfg.reward_type*"/"*
        cfg.reward_subtype * "/" * string(cfg.load_exp_id) * "/agents/"
      leaders = Dict(
        i => torch.load(load_path * string(i) * ".pth")
        for i in 1:current_n_leaders
      )
  end

  train(
    leaders,
    cfg,
    true,
    log_path,
    curriculum_learning
  )

  model = initialize_model(; leaders=leaders, train_flag=false, cfg=cfg)
  adata = [:pos, :orientation, :prev_reward, :prev_obs]
  mdata = [model_polar_order, compute_agent_performance]

  adf, mdf = run!(
    model,
    cfg.test_steps * cfg.act_frequency;
    adata=adata, mdata=mdata, when=cfg.act_frequency,
    # showprogress=true,
  )
  close(logger)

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
    try
      out=read(`$python_exe /homes/physik/weinmann/juliaagents/src/plotting.py -r $(cfg.reward_type) -s $(cfg.reward_subtype)/$(args["output_dir"])/ -e $exp_id`)
      println("Success")
    catch e
      println("Error running plotting script: ", e)
    end
  end
  println("Done plotting for $(cfg.reward_type) with subtype $(cfg.reward_subtype) in experiment $exp_id !")

end

if abspath(PROGRAM_FILE) == @__FILE__
  main()
end
