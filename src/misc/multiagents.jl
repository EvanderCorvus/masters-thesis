using Agents
using Random, LinearAlgebra
using Base.Threads
using PyCall
include("reward.jl")
include("utils.jl")
include("pydata.jl")

@agent struct Follower(ContinuousAgent{2,Float64})
    orientation::Float64 = rand() * 2π - π
    diameter::Float64
    speed::Float64 = 1.0
    torque::Float64 = 0.0
end

@agent struct Leader(ContinuousAgent{2,Float64})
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

@multiagent ABP(Leader, Follower) <: AbstractAgent

function model_step!(model)
    for (a, b) in interacting_pairs(model, model.interaction_range, :all)
        F = abp_interaction!(
            a, b, model.alignment_torque_strength, model.cohesion_torque_strength,
            model.rot_noise_std, model.epsilon, model.env_size
        )
        if !isnothing(F)
            # Force vectors goes from a to b
            a.vel -= F
            b.vel += F
        end
    end
    for a in allagents(model)
        if variant(a) isa Follower
            # TODO: Probably needs to be multiplied by characteristic size (reduced units!)
            a.orientation += model.rotational_diffusion * a.torque * model.dt
            a.torque = 0.0
        end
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
    agent_step!(agent, model, variant(agent))
end

function agent_step!(agent, model, ::Leader)
    act_flag = model.step_count % agent.act_frequency == 0 || model.step_count == 1 #Let one step happend due to random init makeing positions weird
    if act_flag
        crowdedness = zeros(Float64, 6)
        reward = 0.0
        nns = Matrix{Float64}(undef, 2, 0)
        local_orientation = [agent.orientation]

        for neighbor in nearby_agents(agent, model, agent.vision_range)
            delta = neighbor.pos - agent.pos
            relative_vector = delta .- round.(delta ./ model.env_size) .* model.env_size
            nns = hcat(nns, relative_vector)
            local_orientation = vcat(local_orientation, neighbor.orientation)

            d = norm(relative_vector) + eps()
            theta = atan(relative_vector[2], relative_vector[1]) # - agent.orientation
            theta = mod2pi(theta)
            sector = Int(theta ÷ (π / 3))
            @inbounds crowdedness[sector+1] += agent.diameter / d
        end

        # Compute Action
        # mean_orientation = mean(local_orientation)
        relative_orientation = mean(exp.(1im .* local_orientation))
        #relative_orientation = complex_avg * exp(-1im * agent.orientation)
        relative_vector = [real(relative_orientation), imag(relative_orientation)]
        
        obs = vcat(crowdedness, relative_vector)

        if agent.step_count >= agent.batch_size || !model.train_flag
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
        if isempty(nns) || size(nns, 1) == 1
            reward = -0.5 * model.reward_scale
        else
            nns = collect(transpose(nns))
            if model.reward_type == "curvature"
                reward = _get_reward_curvature(
                    nns,
                    model.env_size,
                    model.reward_function,
                    model.reward_scale;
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
        if model.train_flag
            @info "Reward" Train = reward
        else
            @info "Reward" Test = reward
        end
        if model.step_count > 1 && model.train_flag
            @pycall agent.replay_buffer.add_transition(
                agent.prev_obs, agent.prev_action, [agent.prev_reward], obs
            )::Nothing
        end

        agent.prev_obs = obs
        agent.prev_action = action
        agent.prev_reward = reward
        agent.step_count += 1

        if agent.step_count >= agent.batch_size && model.train_flag
            data, info = @pycall agent.replay_buffer.sample(return_info=true)::Tuple{PyObject,Dict{String,Any}}
            loss_actor, loss_critic, entropy, entropy_coeff, td_error = @pycall agent.model.update(data)::Tuple{Float64,Float64,Float64,Float64,PyObject}
            @pycall agent.replay_buffer.update_priority(info["index"], td_error)::Nothing

            @info "Loss" Actor = loss_actor Critic = loss_critic log_step_increment = 0
            @info "Entropy" Entropy = entropy Temperature = entropy_coeff log_step_increment = 0
        end
    end
end

function agent_step!(agent, model, ::Follower)
end

function abp_interaction!(
    a::ABP, b::ABP, alignment_torque_strength::Float64, cohesion_torque_strength::Float64,
    rot_noise_std::Float64, epsilon::Float64, env_size::Float64
)
    # Alignment Torque
    Δθ = b.orientation - a.orientation
    if variant(a) isa Follower
        a.torque += alignment_torque_strength * sin(Δθ)
    end
    if variant(b) isa Follower
        b.torque += alignment_torque_strength * sin(-Δθ)
    end

    delta = b.pos - a.pos
    relative_vector = delta .- round.(delta ./ env_size) .* env_size
    d = norm(relative_vector) + eps()
    # Cohesion Torque
    e_r = relative_vector ./ d
    if variant(a) isa Follower
        a.torque += cohesion_torque_strength * (cos(a.orientation) * e_r[2] - sin(a.orientation) * e_r[1])
    end
    if variant(b) isa Follower
        b.torque -= cohesion_torque_strength * (cos(b.orientation) * e_r[2] - sin(b.orientation) * e_r[1])
    end

    sigma = a.diameter
    if d < 2^(1 / 6) * sigma
        s_over_d = sigma / d
        s_over_d_p8 = s_over_d^8
        s_over_d_p14 = s_over_d^14

        F = 48 * epsilon * (s_over_d_p14 - 0.5 * s_over_d_p8) * relative_vector
        return F
    end
    return nothing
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

function initialize_model(;
    n_followers::Int=64,
    leaders::Dict,
    interaction_range::Float64=1.0,
    env_spacing::Float64=1.0,
    vision_range::Float64=1.0,
    env_size::Float64=5.0,
    rot_noise_std::Float64=0.1,
    rotational_diffusion::Float64=1.0,
    dt::Float64=5e-4,
    cohesion_torque_strength::Float64=1.0,
    alignment_torque_strength::Float64=1.0,
    epsilon::Float64=1.0,
    sigma::Float64=0.5,
    train_flag::Bool=true,
    kwargs...,
)
    space = ContinuousSpace((env_size, env_size); periodic=true, spacing=env_spacing)
    properties = Dict(
        :interaction_range => interaction_range,
        :env_size => env_size,
        :rot_noise_std => rot_noise_std,
        :rotational_diffusion => rotational_diffusion,
        :dt => dt,
        :cohesion_torque_strength => cohesion_torque_strength,
        :alignment_torque_strength => alignment_torque_strength,
        :epsilon => epsilon,
        :reward_type => kwargs[:reward_type],
        :reward_function => generate_reward_func(kwargs[:reward_subtype]),
        :reward_scale => kwargs[:reward_scale],
        :decay_factor => kwargs[:decay_factor],
        :desired_curvature => kwargs[:desired_curvature],
        :ev_factor => kwargs[:ev_factor],
        :step_count => 0,
        :episode_id => 1,
        :train_flag => train_flag,
    )
    model = StandardABM(
        ABP, space;
        agent_step!,
        model_step!,
        properties=properties,
    )
    for _ in 1:n_followers
        add_agent!(
            ABP ∘ Follower,
            model;
            diameter=sigma,
            vel=zeros(Float64, 2),
        )
    end
    for (i, leader_model) in pairs(leaders)
        add_agent!(
            ABP ∘ Leader,
            model;
            diameter=sigma,
            vel=zeros(Float64, 2),
            vision_range=vision_range,
            model=leader_model,
            replay_buffer=SingleAgentPrioritizedReplayBuffer(
                kwargs[:buffer_size],
                kwargs[:batch_size],
                kwargs[:alpha],
                kwargs[:beta],
            ),
            prev_obs=zeros(Float64, kwargs[:obs_dim]),
            prev_action=zeros(Float64, kwargs[:action_dim]),
            act_frequency=kwargs[:act_frequency],
            batch_size=kwargs[:batch_size],
        )
    end
    return model
end

function initialize_model_only_followers(;
    n_followers::Int=64,
    interaction_range::Float64=1.0,
    env_size::Float64=5.0,
    env_spacing::Float64=1.0,
    rot_noise_std::Float64=0.1,
    rotational_diffusion::Float64=1.0,
    dt::Float64=5e-4,
    cohesion_torque_strength::Float64=1.0,
    alignment_torque_strength::Float64=1.0,
    epsilon::Float64=1.0,
    sigma::Float64=0.5,
    kwargs...,
)
    space = ContinuousSpace((env_size, env_size); periodic=true, spacing=env_spacing)
    properties = Dict(
        :interaction_range => interaction_range,
        :env_size => env_size,
        :rot_noise_std => rot_noise_std,
        :rotational_diffusion => rotational_diffusion,
        :dt => dt,
        :cohesion_torque_strength => cohesion_torque_strength,
        :alignment_torque_strength => alignment_torque_strength,
        :epsilon => epsilon,
        :step_count => 0,
        :episode_id => 1,
    )
    model = StandardABM(
        ABP, space;
        model_step!,
        properties=properties,
    )
    for _ in 1:n_followers
        add_agent!(
            ABP ∘ Follower,
            model;
            diameter=sigma,
            vel=zeros(Float64, 2),
        )
    end
    return model
end

function initialize_model_only_leaders(;
    leaders::Dict,
    interaction_range::Float64=1.0,
    env_size::Float64=5.0,
    env_spacing::Float64=1.0,
    vision_range::Float64=1.0,
    rot_noise_std::Float64=0.1,
    rotational_diffusion::Float64=1.0,
    dt::Float64=5e-4,
    cohesion_torque_strength::Float64=1.0,
    alignment_torque_strength::Float64=1.0,
    epsilon::Float64=1.0,
    sigma::Float64=0.5,
    train_flag::Bool=true,
    kwargs...,
)
    space = ContinuousSpace((env_size, env_size); periodic=true, spacing=env_spacing)
    properties = Dict(
        :interaction_range => interaction_range,
        :env_size => env_size,
        :rot_noise_std => rot_noise_std,
        :rotational_diffusion => rotational_diffusion,
        :dt => dt,
        :cohesion_torque_strength => cohesion_torque_strength,
        :alignment_torque_strength => alignment_torque_strength,
        :epsilon => epsilon,
        :reward_type => kwargs[:reward_type],
        :reward_function => generate_reward_func(kwargs[:reward_subtype]),
        :reward_scale => kwargs[:reward_scale],
        :decay_factor => kwargs[:decay_factor],
        :desired_curvature => kwargs[:desired_curvature],
        :ev_factor => kwargs[:ev_factor],
        :step_count => 0,
        :episode_id => 1,
        :train_flag => train_flag,
    )
    model = StandardABM(
        ABP, space;
        agent_step!,
        model_step!,
        properties=properties
    )
    for (i, leader_model) in pairs(leaders)
        add_agent!(
            ABP ∘ Leader,
            model;
            diameter=sigma,
            vel=zeros(Float64, 2),
            vision_range=vision_range,
            model=leader_model,
            replay_buffer=SingleAgentPrioritizedReplayBuffer(
                kwargs[:buffer_size],
                kwargs[:batch_size],
                kwargs[:alpha],
                kwargs[:beta],
            ),
            prev_obs=zeros(Float64, kwargs[:obs_dim]),
            prev_action=zeros(Float64, kwargs[:action_dim]),
            act_frequency=kwargs[:act_frequency],
            batch_size=kwargs[:batch_size],
        )
    end
    return model
end

