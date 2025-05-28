using Statistics
function parse_hparams(config::Dict)
    config["rot_noise_std"] = sqrt(config["dt"]*config["characteristic_size"]*2*config["rotational_diffusion"])
    config["act_frequency"] = ceil(Int64, 2*config["sigma"]/config["dt"])
    @info "Dynamical Arguments" act_frequency = config["act_frequency"] rot_noise_std = config["rot_noise_std"]
    return Dict(Symbol(k) => v for (k, v) in config)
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

function count_directories(directory_path::String)::Int
    # Check if the path exists and is a directory
    if !isdir(directory_path)
        throw(ArgumentError("The path '$directory_path' does not exist or is not a directory."))
    end
    
    # Count the number of directories
    return count(isdir, readdir(directory_path, join=true))
end

function anglewrapper(x::Float64)::Float64
    """Wraps an angle in radians to the range [-π, π)."""
    return mod2pi(x) - π
end