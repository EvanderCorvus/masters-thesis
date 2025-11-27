using Statistics
using LsqFit
include("utils.jl")

function init_reward_function(
    reward_type::String,
    reward_subtype::String,
)
    reward_function = generate_reward_func(reward_subtype)
    if reward_type == "curvature"
        return (nns, env_size, reward_scale; kwargs...) -> _get_reward_curvature(
            nns, env_size, reward_function, reward_scale; kwargs...
        )
    elseif reward_type == "moment_of_inertia"
        return (nns, dist, vision_range, orientation, env_size, reward_scale; kwargs...) -> _get_reward_moment_of_inertia(
            nns, orientation, env_size, reward_function, reward_scale; kwargs...
        )
    else
        error("Unknown reward subtype: $reward_subtype")
    end
end


function _get_reward_curvature(
    nns::Matrix{Float64},
    env_size::Float64,
    reward_function::Function,
    reward_scale::Float64;
    kwargs...
)::Float64

    center_of_mass = mean(nns, dims=1)[:] #NOT PBC because frame of reference is local
    n_neighbors = size(nns, 1)
    @assert n_neighbors > 0

    distances = Array{Float64}(undef, n_neighbors + 1)
    @inbounds @simd for j in 1:n_neighbors
        nns[j, :] -= center_of_mass
        distances[j] = norm(nns[j, :])
    end
    positions = vcat(nns, ([-center_of_mass[1] -center_of_mass[2]]))
    r = circle_fit(positions) + eps()
    proxy_k = 1 / r

    reward = reward_function(
        proxy_k;
        desired_curvature=kwargs[:desired_curvature],
        decay_factor = kwargs[:decay_factor],
    )
    return reward_scale * reward
end

function _get_reward_moment_of_inertia(
    nns::Array{Float64,2},
    orientation::Float64,
    env_size::Float64,
    reward_function::Function,
    reward_scale::Float64;
    kwargs...
)::Float64

    n_neighbors = size(nns, 1)
    if n_neighbors <= 2
        return reward = -0.5 * reward_scale
    end

    local_moment_of_inertia = compute_moment_of_inertia(nns, env_size)

    eig = eigen(Symmetric(local_moment_of_inertia))
    @assert eig.values[1] >= -eps() "$local_moment_of_inertia"
    @assert eig.values[2] >= -eps() "$local_moment_of_inertia"
    eigenvector = eig.vectors[:, argmax(eig.values)]

    if eigenvector[1] < 0
        eigenvector[1] *= -1
        eigenvector[2] *= -1
    end
    # Compute the angle between the eigenvector and the orientation vector

    eigenvector_angle = atan(eigenvector[2], eigenvector[1])

    phi = mod2pi(eigenvector_angle - orientation + π) - π

    reward = reward_scale * reward_function(
        phi=phi,
        lambda1=maximum(eig.values),
        lambda2=minimum(eig.values),
        ev_factor=get(kwargs, :ev_factor, 2.0),
        decay_factor=get(kwargs, :decay_factor, 1.0),
    )
    return reward
end


function generate_reward_func(
    type::String
)::Function
    function_dict = Dict(
        "sine" => custom_sin,
        "cosine" => custom_cos,
        "harmonic_cos_exp" => harmonic_cos_exp,
        "harmonic_sin_exp" => harmonic_sin_exp,
        "harmonic_cos_lorentz" => harmonic_cos_lorentz,
        "harmonic_sin_lorentz" => harmonic_sin_lorentz,
        "sin_exp_prod" => sin_exp_prod,
        "cos_exp_prod" => cos_exp_prod,
        "sin2_exp_prod" => sin2_exp_prod,
        "cos2_exp_prod" => cos2_exp_prod,
        "sin_exp_sum" => sin_exp_sum,
        "cos_exp_sum" => cos_exp_sum,
        "curv_exp" => curv_exp,
        "curv_lorentz" => curv_lorentz,
        "sin_lorentz_sum" => sin_lorentz_sum,
        "cos_lorentz_sum" => cos_lorentz_sum,
        "sin2_lorentz_sum" => sin2_lorentz_sum,
        "sin2_lorentz_prod" => sin2_lorentz_prod,
        "ev_ratio_lorentz" => ev_ratio_lorentz,
        "ev_ratio_exp" => ev_ratio_exp,
        "shifted_ev_ratio_lorentz" => shifted_ev_ratio_lorentz,
        "determinant" => determinant,
        "maxmin" => maxmin,
        "cos_lambda1" => cos_lambda1,
        "sin_lambda1" => sin_lambda1,
        "ev_ratio_expv2" => ev_ratio_expv2,
        "ev_ratio_lorentzv2" => ev_ratio_lorentzv2,
        "sin_expv2_prod" => sin_expv2_prod,
        "sin_expv2_sum" => sin_expv2_sum,
        "sin_lorentzv2_sum" => sin_lorentzv2_sum,
        "cos_expv2_prod" => cos_expv2_prod,
        "identity" => trivial,
        "asymmetry" => asymmetry,
    )
    return function_dict[type]
end

function _get_reward_rotation(
    nns::Matrix{Float64},
    orientation::Float64,
    env_size::Float64,
    reward_function::Function,
    reward_scale::Float64;
    kwargs...
)::Float64
    
    n_neighbors = size(nns, 1)
    # Check if Agent is isolated
    if n_neighbors < 2
        return reward = -0.5 * reward_scale
    end
    y, x = sincos(orientation)
    center_of_mass = mean(nns, dims=1)[:]
    center_of_mass /= norm(center_of_mass)

    rotational_order_param = x*center_of_mass[2] - y*center_of_mass[1]
    reward = reward_scale*reward_function(rotational_order_param;)

    return reward
end

function trivial(
    x;
    kwargs...)
    return x
end

function custom_sin(;
    phi::Float64,
    kwargs...)
    return sin(phi)
end

function asymmetry(;
    lambda1::Float64,
    lambda2::Float64,
    kwargs...,
)::Float64
    return (lambda1 - lambda2) / (lambda1 + lambda2)
end

function custom_cos(;
    phi::Float64,
    kwargs...)
    return cos(phi)
end

function sin_lambda1(;
    phi::Float64,
    lambda1::Float64,
    kwargs...,
)::Float64
    return sin(phi) * lambda1
end

function maxmin(;
    lambda1::Float64,
    lambda2::Float64,
    kwargs...):: Float64
    return lambda1/lambda2
end

function cos_lambda1(;
    phi::Float64,
    lambda1::Float64,
    kwargs...,
)::Float64
    return cos(phi) * lambda1 
end

function determinant(;
    lambda1::Float64,
    lambda2::Float64,
    kwargs...,
)::Float64
    return lambda1 * lambda2
end

function curv_exp(k::Float64; desired_curvature::Float64, decay_factor::Float64, kwargs...)::Float64
    deviation = (1 - k / desired_curvature)^2
    exp_factor = exp(-decay_factor*deviation)
    return exp_factor
end

function curv_lorentz(
    k::Float64; 
    desired_curvature::Float64, 
    decay_factor::Float64, 
    kwargs...)::Float64
    deviation = (1 - k / desired_curvature)^2
    shape_factor = 1 / (1 + decay_factor*deviation)
    return shape_factor
end

function ev_ratio_exp(;
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    kwargs...,
)::Float64

    ev_factor_deviation = (1 - lambda1 / (ev_factor * lambda2))^2
    exp_factor = exp(-decay_factor * ev_factor_deviation)
    return exp_factor
end

function ev_ratio_expv2(;
    lambda1::Float64,
    lambda2::Float64,
    decay_factor::Float64,
    kwargs...,
)::Float64

    ev_factor = (lambda2 / lambda1)
    exp_factor = exp(-decay_factor * ev_factor)
    return exp_factor
end

function cos_expv2_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_expv2(
        lambda1=lambda1,
        lambda2=lambda2,
        decay_factor=decay_factor,
    )
    cosine = cos(phi)

    return exp_factor * cosine
end


function ev_ratio_lorentz(;
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    kwargs...,
)::Float64

    ev_factor_deviation = (1 - lambda1 / (ev_factor * lambda2))^2
    shape_factor = 1 / (1 + decay_factor * ev_factor_deviation)
    return shape_factor
end

function ev_ratio_lorentzv2(;
    lambda1::Float64,
    lambda2::Float64,
    decay_factor::Float64,
    kwargs...)
    ratio = lambda2/lambda1
    shape_factor = 1/(1+decay_factor*ratio)
    return shape_factor
end

function shifted_ev_ratio_lorentz(;
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
    kwargs...,
)::Float64

    ev_factor_deviation = (1 - lambda1 / (ev_factor * lambda2))^2
    shape_factor = 1 / (1 + decay_factor * ev_factor_deviation)
    return shape_factor - 0.5
end

function harmonic_cos_exp(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    cos2 = cos(phi)^2
    product = exp_factor * cos2
    sum = exp_factor + cos2 + 1e-8
    return 2 * product / sum
end

function harmonic_sin_exp(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sin2 = sin(phi)^2
    product = exp_factor * sin2
    sum = exp_factor + sin2 + 1e-8
    return 2 * product / sum
end

function harmonic_sin_lorentz(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentz(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sin2 = sin(phi)^2
    product = shape_factor * sin2
    sum = shape_factor + sin2 + 1e-8
    return 2 * product / sum
end

function harmonic_cos_lorentz(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentz(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    cos2 = cos(phi)^2
    product = shape_factor * cos2
    sum = shape_factor + cos2 + 1e-8
    return 2 * product / sum
end

function sin2_exp_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sin2 = sin(phi)^2

    return exp_factor * sin2
end

function sin_expv2_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_expv2(
        lambda1=lambda1,
        lambda2=lambda2,
        decay_factor=decay_factor,
    )
    sine = sin(phi)

    return exp_factor * sine
end

function sin_expv2_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_expv2(
        lambda1=lambda1,
        lambda2=lambda2,
        decay_factor=decay_factor,
    )
    sinus = sin(phi)

    return 0.5*exp_factor + 0.5*sinus
end

function sin_lorentzv2_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentzv2(
        lambda1=lambda1,
        lambda2=lambda2,
        decay_factor=decay_factor,
    )
    sinus = sin(phi)

    return 0.5*shape_factor + 0.5*sinus
end


function sin_exp_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sinus = sin(phi)

    return 0.5*exp_factor + 0.5*sinus
end


function sin_exp_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sinus = sin(phi)

    return exp_factor * sinus
end



function cos2_exp_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    cos2 = cos(phi)^2

    return exp_factor * cos2
end

function cos_exp_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    cosinus = cos(phi)

    return 0.5*exp_factor + 0.5*cosinus
end

function cos_exp_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    exp_factor = ev_ratio_exp(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    cosine = cos(phi)

    return exp_factor * cosine
end

function sin_lorentz_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentz(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sinus = sin(phi)

    return 0.5*shape_factor + 0.5*sinus
end

function cos_lorentz_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentz(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    cosine = cos(phi)

    return 0.5*shape_factor + 0.5*cosine
end


function sin2_lorentz_sum(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentz(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sin2 = sin(phi)^2

    return 0.5*shape_factor + 0.5*sin2
end

function sin2_lorentz_prod(;
    phi::Float64,
    lambda1::Float64,
    lambda2::Float64,
    ev_factor::Float64,
    decay_factor::Float64,
)::Float64

    shape_factor = ev_ratio_lorentz(
        lambda1=lambda1,
        lambda2=lambda2,
        ev_factor=ev_factor,
        decay_factor=decay_factor,
    )
    sin2 = sin(phi)^2

    return shape_factor * sin2
end


function circle_fit(
    positions::Matrix{Float64},
)::Float64
    n = size(positions, 1)

    x0 = mean(positions[:, 1])
    y0 = mean(positions[:, 2])
    r0 = mean(sqrt.(sum(positions .^ 2, dims=2)))

    # Model: for each point, compute (x - x0)^2 + (y - y0)^2 - r^2
    model(xy, p) = (xy[:, 1] .- p[1]) .^ 2 .+ (xy[:, 2] .- p[2]) .^ 2 .- p[3]^2

    p0 = [x0, y0, r0]
    xy = hcat(positions[:, 1], positions[:, 2])
    fit = curve_fit(model, xy, zeros(n), p0)

    x, y, r = fit.param
    return r
end
