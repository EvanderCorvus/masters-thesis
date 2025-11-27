using Agents
using Random, LinearAlgebra
using Base.Threads
using PyCall

include("reward.jl")
include("utils.jl")
include("pydata.jl")
include("config.jl")

@agent struct ABP(ContinuousAgent{2,Float64})
    orientation::Float64 = rand() * 2π - π
    diameter::Float64
    speed::Float64 = 1.0
    vision_range::Float64 = 1.0
    model::PyObject
    replay_buffer::PyObject
    prev_obs::Vector{Float64}
    prev_action::Vector{Float64}
    prev_reward::Float64 = 0.0
    act_frequency::Int
    batch_size::Int
    step_count::Int = 0
end

function model_step!(model)
    local epsilon::Float64 = model.epsilon
    local env_size::Float64 = model.env_size
    for (a, b) in interacting_pairs(model, model.interaction_range, :all)
        F = abp_interaction!(
            a, b, epsilon, env_size
        )
        if !isnothing(F)
            # Force vectors goes from a to b
            a.vel -= F
            b.vel += F
        end
    end

    for a in allagents(model)
        a.orientation += model.rot_noise_std * randn()
        sine, cosine = sincos(a.orientation)

        a.vel += a.speed .* [cosine, sine]
        move_agent!(a, model, model.dt)
        a.vel = [0.0, 0.0]
        a.orientation = mod2pi(a.orientation + π) - π
    end
    model.step_count += 1
end


function agent_step!(agent, model)
    act_flag = model.step_count % agent.act_frequency == 0 || model.step_count == 1 #Let one step happend due to random init makeing positions weird
    if act_flag
        local num_vision_sectors::Int = model.num_vision_sectors
        local obs_space_scale::Float64 = model.obs_space_scale
        local reward_scale::Float64 = model.reward_scale
        local env_size::Float64 = model.env_size
        local act_frequency::Int = agent.act_frequency
        local interaction_range::Float64 = model.interaction_range
        local obs_dim::Int = model.obs_dim
        local train_flag::Bool = model.train_flag
        local reward_type::String = model.reward_type

        crowdedness = zeros(Float64, num_vision_sectors)
        reward = 0.0
        
        neighbors = collect(nearby_agents(agent, model, agent.vision_range))
        n_neighbors = length(neighbors)
        nns = Matrix{Float64}(undef, n_neighbors, 2)
        local_orientation = Vector{Float64}(undef, n_neighbors + 1)
        local_orientation[1] = agent.orientation

        for (i, neighbor) in pairs(neighbors)
            delta = neighbor.pos - agent.pos
            relative_vector = delta .- round.(delta ./ env_size) .* env_size
            # nns = hcat(nns, relative_vector)
            nns[i, :] = relative_vector
            # local_orientation = vcat(local_orientation, neighbor.orientation)
            local_orientation[i+1] = neighbor.orientation

            d = norm(relative_vector) + eps()
            theta = atan(relative_vector[2], relative_vector[1]) # - agent.orientation
            theta = mod2pi(theta)
            sector = Int(theta ÷ (2*π / num_vision_sectors))
            @inbounds crowdedness[sector+1] += obs_space_scale * agent.diameter / d 
        end

        # Compute Action 
        if obs_dim == num_vision_sectors
            obs = crowdedness
        else
            relative_orientation = mean(exp.(1im .* local_orientation))
            relative_vector = [real(relative_orientation), imag(relative_orientation)]
            
            obs = vcat(crowdedness, relative_vector)
        end
        
        if agent.step_count >= agent.batch_size || !train_flag
            action = @pycall agent.model.act(obs)::Vector{Float32}
            #agent.orientation = mod2pi(convert(Float64, action[1]) + π) - π
            agent.orientation = convert(Float64, action[1])
            agent.speed = convert(Float64, action[2])
        else
            random_orientation = rand() * 2π - π
            agent.orientation = random_orientation
            agent.speed = 1.0
            action = [random_orientation, agent.speed]
        end

        # Compute Reward
        if isempty(nns) || size(nns, 1) < 3
            reward = -0.5 * reward_scale
        else
            # nns = collect(transpose(nns))
            if reward_type == "curvature"
                reward = _get_reward_curvature(
                    nns,
                    env_size,
                    model.reward_function,
                    reward_scale;
                    desired_curvature=model.desired_curvature,
                    decay_factor=model.decay_factor,
                )
            elseif model.reward_type == "moment_of_inertia"
                reward = _get_reward_moment_of_inertia(
                    nns,
                    agent.orientation,
                    model.env_size,
                    model.reward_function,
                    model.reward_scale;
                    ev_factor=model.ev_factor,
                    decay_factor=model.decay_factor,
                )
            elseif model.reward_type == "rotation"
                reward = _get_reward_rotation(
                    nns,
                    agent.orientation,
                    model.env_size,
                    model.reward_function,
                    model.reward_scale;
                )
            else
                error("Unknown reward type: $(model.reward_type)")
            end
        end
        if train_flag
            @info "Reward" Train = reward
        else
            @info "Reward" Test = reward
        end
        if model.step_count > 1 && train_flag
            @pycall agent.replay_buffer.add_transition(
                agent.prev_obs, agent.prev_action, [agent.prev_reward], obs
            )::Nothing
        end

        agent.prev_obs = obs
        agent.prev_action = action
        agent.prev_reward = reward
        agent.step_count += 1

        if agent.step_count >= agent.batch_size && train_flag
            # data, info = @pycall agent.replay_buffer.sample(return_info=true)::Tuple{PyObject,Dict{String,Any}}
            loss_actor, loss_critic, entropy, entropy_coeff = @pycall agent.model.update(
                agent.replay_buffer
            )::Tuple{Float64,Float64,Float64,Float64}
            # @pycall agent.replay_buffer.update_priority(info["index"], td_error)::Nothing

            @info "Loss" Actor = loss_actor Critic = loss_critic log_step_increment = 0
            @info "Entropy" Entropy = entropy Temperature = entropy_coeff log_step_increment = 0
        end
    end
end

function abp_interaction!(
    a::ABP, b::ABP, epsilon::Float64, env_size::Float64
)
    delta = b.pos - a.pos
    relative_vector = delta .- round.(delta ./ env_size) .* env_size
    d = norm(relative_vector) + eps()  # Avoid division by zero

    s_over_d = a.diameter / d
    s_over_d_p8 = s_over_d^8
    s_over_d_p14 = s_over_d^14

    F = 48 * epsilon * (s_over_d_p14 - 0.5 * s_over_d_p8) * relative_vector
    return F
end

function reset!(model)
    for a in allagents(model)
        move_agent!(a, model)
        a.vel = zeros(Float64, 2)
        a.orientation = rand() * 2π - π
        a.speed = 1.0
    end
    model.episode_id += 1
    model.step_count = 0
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
    decay_factor::Float64
    desired_curvature::Float64
    ev_factor::Float64

    num_vision_sectors::Int
    obs_dim::Int

    step_count::Int
    episode_id::Int
    train_flag::Bool
end

function initialize_model(;
    leaders::Dict{Int,PyObject},
    cfg::Config,
    train_flag::Bool=true,
)::StandardABM
    space = ContinuousSpace((cfg.env_size, cfg.env_size); periodic=true, spacing=cfg.env_spacing)
    properties = Properties(
        cfg.env_size,
        cfg.rot_noise_std,
        cfg.epsilon,
        cfg.interaction_range,
        cfg.dt,
        cfg.reward_type,
        cfg.reward_subtype,
        generate_reward_func(cfg.reward_subtype),
        cfg.reward_scale,
        cfg.obs_space_scale,
        cfg.decay_factor,
        cfg.desired_curvature,
        cfg.ev_factor,
        cfg.num_vision_sectors,
        cfg.obs_dim,
        0,
        1,
        train_flag,
    )
    # properties = Dict(
    #     :interaction_range => cfg.interaction_range,
    #     :env_size => cfg.env_size,
    #     :rot_noise_std => cfg.rot_noise_std,
    #     :rotational_diffusion => cfg.rotational_diffusion,
    #     :dt => cfg.dt,
    #     :epsilon => cfg.epsilon,
    #     :reward_type => cfg.reward_type,
    #     :reward_subtype => cfg.reward_subtype,
    #     :reward_function => generate_reward_func(cfg.reward_subtype),
    #     :reward_scale => cfg.reward_scale,
    #     :obs_space_scale => cfg.obs_space_scale,
    #     :decay_factor => cfg.decay_factor,
    #     :desired_curvature => cfg.desired_curvature,
    #     :ev_factor => cfg.ev_factor,
    #     :num_vision_sectors => cfg.num_vision_sectors,
    #     :obs_dim => cfg.obs_dim,
    #     :step_count => 0,
    #     :episode_id => 1,
    #     :train_flag => train_flag,
    # )
    model = StandardABM(
        ABP, space;
        agent_step!,
        model_step!,
        properties=properties
    )
    for (i, leader_model) in pairs(leaders)
        add_agent!(
            ABP,
            model;
            diameter=cfg.sigma,
            vel=zeros(Float64, 2),
            vision_range=cfg.vision_range,
            model=leader_model,
            replay_buffer=SingleAgentPrioritizedReplayBuffer(
                cfg.buffer_size,
                cfg.batch_size,
                cfg.alpha,
                cfg.beta,
            ),
            prev_obs=zeros(Float64, cfg.obs_dim),
            prev_action=zeros(Float64, cfg.action_dim),
            act_frequency=cfg.act_frequency,
            batch_size=cfg.batch_size,
        )
    end
    return model
end

