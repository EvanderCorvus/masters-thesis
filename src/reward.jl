using Statistics
using LsqFit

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
    @inbounds @simd for j in 1:n_neighbors
        nns[j, :] -= center_of_mass
        distances[j] = norm(nns[j, :])
    end
    # positions = vcat(nns, (-center_of_mass)')
    distances[end] = norm(center_of_mass)
    # r = circle_fit(positions) + eps()
    # proxy_k = 1 / r


    # scatter = nns' * nns
    # eigenvalues, _ = eigen(Symmetric(scatter))
    # order = sortperm(eigenvalues, rev=true)
    # eigenvalues = eigenvalues[order]
    
    # proxy_k = minimum(eigenvalues)/sum(eigenvalues)
    
    r = median(distances) + eps()
    proxy_k = 1 / r
    # reward = reward_function(proxy_k; kwargs...)
    reward = proxy_k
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

function curv_exp(k::Float64; desired_curvature::Float64=1.0)::Float64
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

function circle_fit(
    positions::Matrix{Float64},
    )::Float64
    n = size(positions, 1)

    x0 = mean(positions[:, 1])
    y0 = mean(positions[:, 2])
    r0 = mean(sqrt.(sum(positions.^2, dims=2)))

    # Model: for each point, compute (x - x0)^2 + (y - y0)^2 - r^2
    model(p, xy) = (xy[1] - p[1])^2 + (xy[2] - p[2])^2 - p[3]^2

    p0 = [x0, y0, r0]
    # Fix: ensure xdata is a Vector{Vector{Float64}}, not a Vector{SubArray}
    xdata = [vec(positions[i, :]) for i in 1:n]
    fit = curve_fit(model, xdata, zeros(n), p0)
    x, y, r = fit.param
    return r
end