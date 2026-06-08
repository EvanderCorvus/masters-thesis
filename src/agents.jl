using Agents
using Random, LinearAlgebra
using Base.Threads
using PyCall
using NearestNeighbors
using StaticArrays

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

        a.vel += a.speed .* SVector{2,Float64}(cosine, sine)
        move_agent!(a, model, model.dt)
        a.vel = SVector{2,Float64}(0.0, 0.0)
        a.orientation = mod2pi(a.orientation + π) - π
    end
    model.step_count += 1

    ############# LOGGING ############
    should_increment = false
    if model.sum_reward != 0.0
        n_agents = nagents(model)
        if model.train_flag
            @info "AvgReward" Train = model.sum_reward / n_agents log_step_increment = 0
        else
            @info "AvgReward" Test = model.sum_reward / n_agents log_step_increment = 0
        end
        model.sum_reward = 0.0
        should_increment = true
    end
    if model.update_count > 0
        cnt = model.update_count
        avg_actor = model.sum_loss_actor / cnt
        avg_critic = model.sum_loss_critic / cnt
        avg_entropy = model.sum_entropy / cnt
        avg_entropy_coeff = model.sum_entropy_coeff / cnt

        @info "AvgLoss" Actor = avg_actor Critic = avg_critic log_step_increment = 0
        @info "AvgEntropy" Entropy = avg_entropy Temperature = avg_entropy_coeff log_step_increment = 0

        # Reset accumulators
        model.sum_loss_actor = 0.0
        model.sum_loss_critic = 0.0
        model.sum_entropy = 0.0
        model.sum_entropy_coeff = 0.0
        model.update_count = 0
        should_increment = true
    end
    if should_increment
        @info "" log_step_increment = 1
    end
end

@inline function pbc_displacement(p1, p2, env_size)
    dx = p2[1] - p1[1]
    dy = p2[2] - p1[2]
    dx -= env_size * round(dx / env_size)
    dy -= env_size * round(dy / env_size)
    return SVector{2, Float64}(dx, dy)
end

function compute_observation(
    agent::ABP, 
    model::StandardABM
    )::Tuple{Vector{Float64}, Matrix{Float64}}

    local num_vision_sectors::Int = model.num_vision_sectors
    local obs_space_scale::Float64 = model.obs_space_scale
    local env_size::Float64 = model.env_size
    local obs_dim::Int = model.obs_dim

    crowdedness = zeros(Float64, num_vision_sectors)
        
    neighbors = collect(nearby_agents(agent, model, agent.vision_range))
    n_neighbors = length(neighbors)
    nns = Matrix{Float64}(undef, n_neighbors, 2)
    local_orientation = Vector{Float64}(undef, n_neighbors + 1)
    local_orientation[1] = agent.orientation

    for (i, neighbor) in pairs(neighbors)
        # delta = neighbor.pos - agent.pos
        # relative_vector = delta .- round.(delta ./ env_size) .* env_size
        relative_vector = pbc_displacement(agent.pos, neighbor.pos, env_size)
        nns[i, :] = relative_vector
        local_orientation[i+1] = neighbor.orientation

        d = norm(relative_vector) + eps()
        theta = atan(relative_vector[2], relative_vector[1])
        theta = mod2pi(theta)
        sector = Int(theta ÷ (2*π / num_vision_sectors))
        @inbounds crowdedness[sector+1] += obs_space_scale * agent.diameter / d 
    end

    # Compute Observation
    if obs_dim == num_vision_sectors
        obs = crowdedness
    else
        relative_orientation = mean(exp.(1im .* local_orientation))
        relative_vector = SVector{2,Float64}(real(relative_orientation), imag(relative_orientation))
        
        obs = vcat(crowdedness, relative_vector)
    end
    return obs, nns
end

function agent_step!(agent, model)
    act_flag = model.step_count % agent.act_frequency == 0 || model.step_count == 1
    if act_flag
        local reward_scale::Float64 = model.reward_scale
        local env_size::Float64 = model.env_size
        local act_frequency::Int = agent.act_frequency
        local interaction_range::Float64 = model.interaction_range
        local train_flag::Bool = model.train_flag
        local reward_type::String = model.reward_type

        reward = 0.0
        obs, nns = compute_observation(agent, model)
        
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
            elseif reward_type == "moment_of_inertia"
                reward = _get_reward_moment_of_inertia(
                    nns,
                    agent.orientation,
                    env_size,
                    model.reward_function,
                    reward_scale;
                    ev_factor=model.ev_factor,
                    decay_factor=model.decay_factor,
                )
            elseif reward_type == "rotation"
                reward = _get_reward_rotation(
                    nns,
                    agent.orientation,
                    env_size,
                    model.reward_function,
                    reward_scale;
                )
            else
                error("Unknown reward type: $(model.reward_type)")
            end
        end
        
        model.sum_reward += reward
        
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
            loss_actor, loss_critic, entropy, entropy_coeff = @pycall agent.model.update(
                agent.replay_buffer
            )::Tuple{Float64,Float64,Float64,Float64}

            model.sum_loss_actor += loss_actor
            model.sum_loss_critic += loss_critic
            model.sum_entropy += entropy
            model.sum_entropy_coeff += entropy_coeff
            model.update_count += 1
        end
    end
end

function abp_interaction!(
    a::ABP, b::ABP, epsilon::Float64, env_size::Float64
)
    # delta = b.pos - a.pos
    # relative_vector = delta .- round.(delta ./ env_size) .* env_size
    relative_vector = pbc_displacement(a.pos, b.pos, env_size)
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
        a.vel = SVector{2,Float64}(0.0, 0.0)
        a.orientation = rand() * 2π - π
        a.speed = 1.0
    end
    model.episode_id += 1
    model.step_count = 0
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
        cfg.obs_space_type,
        cfg.decay_factor,
        cfg.desired_curvature,
        cfg.ev_factor,
        cfg.num_vision_sectors,
        cfg.obs_dim,
        0,
        1,
        train_flag,
        # initialize accumulators to zero
        0.0, # sum_reward
        0.0, # sum_loss_actor
        0.0, # sum_loss_critic
        0.0, # sum_entropy
        0.0, # sum_entropy_coeff
        0    # update_count
    )
    model = StandardABM(
        ABP, space;
        agent_step!,
        model_step!,
        properties=properties,
    )
    for (i, leader_model) in pairs(leaders)
        add_agent!(
            ABP,
            model;
            diameter=cfg.sigma,
            vel=SVector{2,Float64}(0.0, 0.0),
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

