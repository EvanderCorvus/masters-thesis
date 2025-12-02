using Hyperopt

include("leaders.jl")

function evaluate_hyperparams(
    config::Dict,
    scanning_hyperparams::Dict,
)
    for (param, value) in scanning_hyperparams
        config[param] = value
    end
    cfg = parse_cfg(config)

    curriculum_learning = get(config, "curriculum_learning", false)
    start_n_leaders = get(config, "start_n_leaders", 8)
    current_n_leaders::Int = curriculum_learning ? start_n_leaders : cfg.n_leaders

    leaders = Dict(
        i => torch.load(load_path * string(i) * ".pth")
        for i in 1:current_n_leaders
    )
    
    ### Train ###
    train(leaders, cfg, curriculum_learning)

    ### Evaluation ###
    adata = [:prev_reward]
    run!(
        model,
        cfg.test_steps * cfg.act_frequency;
        adata=adata, when=cfg.act_frequency,
    )
    total_reward = sum(adf.prev_reward)
    return -total_reward
end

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


ho = @hyperopt for i=20
    sampler = RandomSampler()
    scanning_hyperparams = Dict(
        "learning_rate_actor" => loguniform(1e-6, 1e-4),
        "learning_rate_critic" => loguniform(1e-6, 1e-4),
        "entropy_coeff" => uniform(0.1, 2.0),
    )

