using Statistics
using ArgParse

export agent_color

function parse_hparams(config::Dict)
    config["rot_noise_std"] = sqrt(config["dt"] * config["characteristic_size"] * 2 * config["rotational_diffusion"])
    config["act_frequency"] = ceil(Int64, 1e-1 / (config["rotational_diffusion"] * config["dt"]))
    config["interaction_range"] = 2^(1 / 6) * config["sigma"]

    @info "Dynamical Arguments" act_frequency = config["act_frequency"] rot_noise_std = config["rot_noise_std"] interaction_range = config["interaction_range"]
    return Dict(Symbol(k) => v for (k, v) in config)
end

function global_polar_order(orientations::Array{Float64,1})::Float64
    # Calculate the mean orientation vector
    complex_avg = mean(exp.(1im .* orientations))
    order = abs(complex_avg)
    return order
end

function model_polar_order(model)
    orientations = [agent.orientation for agent in allagents(model)]
    return global_polar_order(orientations)
end

# For now just for moment_of_inertia
function compute_agent_performance(model)::Vector{Tuple{Float64, Float64, Float64}}
    performance = Tuple{Float64, Float64, Float64}[]
    local env_size::Float64 = model.env_size
    for agent in allagents(model)

        neighbors = collect(nearby_agents(agent, model, agent.vision_range))
        n_neighbors = length(neighbors)
        nns = Matrix{Float64}(undef, n_neighbors, 2)

        for (i, neighbor) in pairs(neighbors)
            delta = neighbor.pos - agent.pos
            relative_vector = delta .- round.(delta ./ env_size) .* env_size
            nns[i, :] = relative_vector
        end
        if isempty(nns) || size(nns, 1) < 3
            theta = 100.0
            lambda1 = 0.0
            lambda2 = 0.0
        else
            # nns = collect(transpose(nns))
            moment_of_inertia = compute_moment_of_inertia(
                nns, env_size
            )
            eig = eigen(Symmetric(moment_of_inertia))
            @assert eig.values[1] >= -1e7 "$moment_of_inertia"
            @assert eig.values[2] >= -1e7 "$moment_of_inertia"
            eigenvector = eig.vectors[:, argmax(eig.values)]

            if eigenvector[1] < 0
                eigenvector[1] *= -1
                eigenvector[2] *= -1
            end

            eigenvector_angle = atan(eigenvector[2], eigenvector[1])
            theta = mod2pi(eigenvector_angle - agent.orientation + π) - π
            lambda1 = maximum(eig.values)
            lambda2 = minimum(eig.values)
        end

        push!(performance,
            (
                theta, lambda1, lambda2
            )
        )
    end
    return performance
end

function model_rewards(model)
    rewards = [agent.reward for agent in allagents(model) if agent isa Leader]
    return mean(rewards), std(rewards)
end

function center_of_mass_PBC(
    states::Matrix{Float64},
    env_size::Float64
)::Vector{Float64}

    thetas = (2π / env_size) .* states
    center_of_mass = Vector{Float64}(undef, 2)

    for i in eachindex(center_of_mass)
        col = @view thetas[:, i]
        xi = mean(cos, col)
        zeta = mean(sin, col)
        phi = atan(-zeta, -xi) + π
        center_of_mass[i] = env_size * phi / (2π)
    end
    return center_of_mass
end

function compute_moment_of_inertia(
    nns::Matrix{Float64},
    env_size::Float64,
)::Matrix{Float64}

    n_neighbors = size(nns, 1)
    local_moment_of_inertia = zeros(2, 2)
    center_of_mass = mean(nns, dims=1)[:] #NOT PBC because frame of reference is local

    # Compute moment of inertia for the particle istelf
    r2 = norm(center_of_mass)^2
    local_moment_of_inertia[1, 1] += r2 - (center_of_mass[1] * center_of_mass[1])
    local_moment_of_inertia[2, 2] += r2 - (center_of_mass[2] * center_of_mass[2])
    # No Minus since particle_pos = -center_of_mass
    local_moment_of_inertia[1, 2] += center_of_mass[1] * center_of_mass[2]

    @inbounds for i in 1:n_neighbors
        relative_pos = nns[i, :] .- center_of_mass
        r2 = norm(relative_pos)^2

        local_moment_of_inertia[1, 1] += r2 - (relative_pos[1] * relative_pos[1])
        local_moment_of_inertia[2, 2] += r2 - (relative_pos[2] * relative_pos[2])
        local_moment_of_inertia[1, 2] += -(relative_pos[1] * relative_pos[2])
    end
    local_moment_of_inertia[2, 1] = local_moment_of_inertia[1, 2]
    # Add small perturbation to avoid singularity
    local_moment_of_inertia += eps() * I

    return local_moment_of_inertia
end

function analytic_eigen_2x2(
    a::Float64,
    b::Float64,
    d::Float64
)::Tuple{Float64, Float64, Vector{Float64}}
    t = (a + d) * 0.5
    s = sqrt(((a - d) * 0.5)^2 + b^2)
    λ1 = t + s   # larger
    λ2 = t - s   # smaller
    if abs(b) < 1e-12
        # diagonal (or nearly) — choose canonical basis
        if a >= d
            v1 = [1.0, 0.0]
            v2 = [0.0, 1.0]
        else
            v1 = [0.0, 1.0]
            v2 = [1.0, 0.0]
        end
    else
        v1 = [b, λ1 - a]
        v1 /= norm(v1)
        # v2 = [b, λ2 - a]
        # v2 /= norm(v2)
    end
    if v1[1] < 0
        v1[1] *= -1
        v1[2] *= -1
    end

    return λ1, λ2, v1
end

function compute_analytic_eigen_2x2(
    nns::Matrix{Float64},
    env_size::Float64,
)::Tuple{Float64, Float64, Vector{Float64}}
    moment_of_inertia = compute_moment_of_inertia(
        nns, env_size
    )
    a = moment_of_inertia[1, 1]
    b = moment_of_inertia[1, 2]
    d = moment_of_inertia[2, 2]

    return analytic_eigen_2x2(a,b,d)
end

function count_directories(directory_path::String)::Int
    # Check if the path exists and is a directory
    if !isdir(directory_path)
        throw(ArgumentError("The path '$directory_path' does not exist or is not a directory."))
    end

    # Count the number of directories
    return count(isdir, readdir(directory_path, join=true))
end

function apply_angle_periodicity(x::Float64)::Float64
    """Wraps an angle in radians to the range [-π, π)."""
    return mod2pi(x) - π
end

function calculate_agent_size(
    particle_diameter, 
    env_size, 
    video_resolution=(800, 800), 
    scale_factor=1.0
    )
    # Handle different input types for env_size
    if isa(env_size, Number)
        env_width, env_height = env_size, env_size
    elseif isa(env_size, Tuple) && length(env_size) == 2
        env_width, env_height = env_size
    else
        error("env_size must be a number (for square) or tuple (width, height)")
    end

    # Get video dimensions
    video_width, video_height = video_resolution

    # Calculate pixels per unit in each dimension
    pixels_per_unit_x = video_width / env_width
    pixels_per_unit_y = video_height / env_height

    # Use the smaller ratio to ensure particles fit properly in both dimensions
    pixels_per_unit = min(pixels_per_unit_x, pixels_per_unit_y)

    # Calculate agent size in pixels
    # The particle diameter in axis units × pixels per unit × scale factor
    agent_size = particle_diameter * pixels_per_unit * scale_factor

    # Ensure minimum size for visibility
    agent_size = max(agent_size, 1.0)

    return round(Int, agent_size)
end

function parse_commandline()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--reward_type", "-r"
        help = "Type of reward"
        arg_type = String
        default = "moment_of_inertia"

        "--reward_subtype", "-s"
        help = "Subtype of reward"
        arg_type = String
        default = nothing

        "--exp_id", "-e"
        help = "Experiment ID"
        arg_type = String
        default = nothing

        "--output_dir", "-o"
        arg_type = String
        default=nothing

        "--vision_range", "-v"
        help = "Vision range of agents"
        arg_type = Float64
        default = nothing

        "--n_leaders", "-n"
        help = "Number of leader agents"
        arg_type = Int
        default = nothing

        "--rotational_diffusion", "-d"
        arg_type=Float64
        default = nothing

        "--relative_action_time_scale", "-a"
        arg_type=Float64
        default = nothing

        "--ev_factor", "-f"
        arg_type=Float64
        default=nothing

    end
    return parse_args(s)
end

function agent_color(agent)
    return variant(agent) isa Leader ? "#e7421f" : "#247bea"
end

