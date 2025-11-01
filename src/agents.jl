using Agents
using Random, LinearAlgebra
using Base.Threads
using PyCall
include("reward.jl")
include("utils.jl")
include("pydata.jl")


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
    for (a, b) in interacting_pairs(model, model.interaction_range, :all)
        F = abp_interaction!(
            a, b, model.epsilon, model.env_size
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
            @inbounds crowdedness[sector+1] += model.obs_space_scale * agent.diameter / d 
        end

        # Compute Action
        relative_orientation = mean(exp.(1im .* local_orientation))
        relative_vector = [real(relative_orientation), imag(relative_orientation)]
        
        obs = vcat(crowdedness, relative_vector)
        # obs = crowdedness
        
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
                if size(nns, 2) == 2 # collinear points have infinite solutions
                    reward = -0.5 * model.reward_scale
                else
                    reward = _get_reward_moment_of_inertia(
                        nns,
                        agent.orientation,
                        model.env_size,
                        model.reward_function,
                        model.reward_scale;
                        ev_factor=model.ev_factor,
                        decay_factor=model.decay_factor,
                    )
                end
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


function initialize_model(;
    leaders::Dict,
    interaction_range::Float64=1.0,
    env_size::Float64=5.0,
    env_spacing::Float64=1.0,
    vision_range::Float64=1.0,
    rot_noise_std::Float64=0.1,
    rotational_diffusion::Float64=1.0,
    dt::Float64=5e-4,
    epsilon::Float64=1.0,
    sigma::Float64=0.5,
    train_flag::Bool=true,
    reward_type::String="moment_of_inertia",
    kwargs...,
)
    space = ContinuousSpace((env_size, env_size); periodic=true, spacing=env_spacing)
    properties = Dict(
        :interaction_range => interaction_range,
        :env_size => env_size,
        :rot_noise_std => rot_noise_std,
        :rotational_diffusion => rotational_diffusion,
        :dt => dt,
        :epsilon => epsilon,
        :reward_type => reward_type,
        :reward_subtype => kwargs[:reward_subtype],
        :reward_function => generate_reward_func(kwargs[:reward_subtype]),
        :reward_scale => kwargs[:reward_scale],
        :obs_space_scale => kwargs[:obs_space_scale],
        :decay_factor => get(kwargs,:decay_factor, nothing),
        :desired_curvature => get(kwargs,:desired_curvature, nothing),
        :ev_factor => get(kwargs,:ev_factor, nothing),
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
            ABP,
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

