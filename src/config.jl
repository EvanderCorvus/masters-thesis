using OrderedCollections

struct Config
    n_leaders::Int
    reward_type::String
    reward_subtype::String
    reward_scale::Float64

    obs_space_scale::Float64
    obs_space_type::String

    decay_factor::Float64
    ev_factor::Float64
    desired_curvature::Float64

    env_size::Float64
    env_spacing::Float64
    vision_range::Float64

    rotational_diffusion::Float64
    rot_noise_std::Float64
    characteristic_size::Float64

    epsilon::Float64
    sigma::Float64
    interaction_range::Float64
    dt::Float64

    n_steps::Int
    n_episodes::Int
    test_steps::Int
    act_frequency::Int

    buffer_size::Int
    batch_size::Int
    alpha::Float64
    beta::Float64

    frame_rate::Int

    future_discount_factor::Float64
    polyak_tau::Float64
    entropy_coeff::Float64
    learning_rate_entropy::Float64

    obs_dim::Int
    num_vision_sectors::Int
    action_dim::Int
    act_scaling::Vector{Float64}
    act_offset::Vector{Float64}

    learning_rate_actor::Float64
    hidden_dims_actor::Vector{Int}
    grad_clip_actor::Float64

    learning_rate_critic::Float64
    hidden_dims_critic::Vector{Int}
    grad_clip_critic::Float64

    recurrent::Bool
    load_model::Bool
    load_exp_id::Int
end

function parse_cfg(config::OrderedDict{String,Any})::Config
    relative_action_time_scale = get(config, "relative_action_time_scale", 0.1)::Float64
    rot_noise_std = sqrt(config["dt"] * config["characteristic_size"] * 2 * config["rotational_diffusion"])
    act_frequency = ceil(Int64,  relative_action_time_scale / (config["rotational_diffusion"] * config["dt"]))
    interaction_range = 2^(1 / 6) * config["sigma"]

    @info "Dynamical Arguments" act_frequency = act_frequency rot_noise_std = rot_noise_std interaction_range = interaction_range

    return Config(
        config["n_leaders"],
        config["reward_type"],
        config["reward_subtype"],
        config["reward_scale"],
        config["obs_space_scale"],
        get(config, "obs_space_type", "metric")::String,
        get(config, "decay_factor", 0.0)::Float64,
        get(config, "ev_factor", 0.0)::Float64,
        get(config, "desired_curvature", 0.0)::Float64,
        config["env_size"],
        config["env_spacing"],
        config["vision_range"],
        config["rotational_diffusion"],
        rot_noise_std,
        config["characteristic_size"],
        config["epsilon"],
        config["sigma"],
        interaction_range,
        config["dt"],
        config["n_steps"],
        config["n_episodes"],
        config["test_steps"],
        act_frequency,
        Int(config["buffer_size"])::Int,
        config["batch_size"],
        config["alpha"],
        config["beta"],
        config["frame_rate"],
        config["future_discount_factor"],
        config["polyak_tau"],
        config["entropy_coeff"],
        config["learning_rate_entropy"],
        config["obs_dim"],
        config["num_vision_sectors"],
        config["action_dim"],
        config["act_scaling"],
        config["act_offset"],
        config["learning_rate_actor"],
        config["hidden_dims_actor"],
        config["grad_clip_actor"],
        config["learning_rate_critic"],
        config["hidden_dims_critic"],
        config["grad_clip_critic"],
        get(config, "recurrent", false)::Bool,
        get(config, "load_model", false)::Bool,
        get(config, "load_exp_id", -1)::Int,
    )
end


mutable struct Properties
    env_size::Float64

    rot_noise_std::Float64
    epsilon::Float64
    interaction_range::Float64
    dt::Float64

    reward_type::String
    reward_subtype::String
    reward_function::Function
    reward_scale::Float64
    obs_space_scale::Float64
    obs_space_type::String
    decay_factor::Float64
    desired_curvature::Float64
    ev_factor::Float64

    num_vision_sectors::Int
    obs_dim::Int

    step_count::Int
    episode_id::Int
    train_flag::Bool

    
    sum_reward::Float64
    sum_loss_actor::Float64
    sum_loss_critic::Float64
    sum_entropy::Float64
    sum_entropy_coeff::Float64
    update_count::Int
end