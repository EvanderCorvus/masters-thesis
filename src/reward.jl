using Statistics
function _get_reward_curvature(
    nns::Matrix{Float64},
    env_size::Float64,
    reward_function::Function,
    reward_scale::Float64;
    kwargs...
    )::Float64

    center_of_mass = center_of_mass_PBC(nns, env_size)
    n_neighbors = size(nns, 1)
    @assert n_neighbors > 0
    
    distances = Array{Float64}(undef, n_neighbors+1)
    for j in 1:n_neighbors
        nns[j, :] -= center_of_mass
        distances[j] = norm(nns[j, :])
    end
    # Add the distance from particle to the center of mass
    distances[n_neighbors+1] = norm(center_of_mass)
    
    r = median(distances)
    reward = reward_function(r; kwargs...)
    return reward
end

function generate_reward_func_dict(type::String)::Function
    function_dict = Dict(
        "sine" => custom_sin,
        "cosine" => custom_cos,
        "harmonic_cos_exp" => harmonic_cos_exp,
        "harmonic_sin_exp" => harmonic_sin_exp,
        "harmonic_sin_exp2" => harmonic_sin_exp2,
        "sin_exp4" => sin_exp4,
        "cos_exp4" => cos_exp4,
        "sin_exp" => sin_exp,
        "cos_exp" => cos_exp,
        "curv_exp" => curv_exp,
    )
    return function_dict[type]
end

function curv_exp(r::Float64; desired_curvature::Float64=2.0)::Float64
    r += eps()
    k = 1/r
    deviation = (1 - k/desired_curvature)^2
    exp_factor = exp(-deviation)
    return exp_factor
end

function custom_sin(;
    phi::Float64)
    return sin(phi)
end
function custom_cos(;
    phi::Float64)
    return cos(phi)
end

function harmonic_cos_exp(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    cos2 = cos(phi)^2
    product = exp_factor*cos2
    sum = exp_factor + cos2 + 1e-8
    return 2*product/sum
end

function harmonic_sin_exp(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    sin2 = sin(phi)^2
    product = exp_factor*sin2
    sum = exp_factor + sin2 + 1e-8
    return 2*product/sum
end

function harmonic_sin_exp2(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    sinus = sin(phi)
    product = exp_factor*sinus
    sum = abs(exp_factor + sinus) + 1e-8
    return 2*product/sum
end

function sin_exp4(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    sinus = sin(phi)
    
    return exp_factor*sinus
end

function sin_exp(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    sin2= sin(phi)^2
    
    return exp_factor*sin2
end

function cos_exp(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    cos2 = cos(phi)^2
    
    return exp_factor*cos2
end

function cos_exp4(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    )::Float64

    ev_factor_deviation = (1 - lambda1/(ev_factor*lambda2))
    exp_factor = exp(-decay_factor*ev_factor_deviation^2)
    cosine = cos(phi)
    
    return exp_factor*cosine
end