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
    positions = vcat(nns, ([-center_of_mass[1] -center_of_mass[2]]))
    r = circle_fit(positions) + eps()
    proxy_k = 1 / r

    reward = reward_function(
        proxy_k; 
        desired_curvature = kwargs[:desired_curvature]
    )
    return reward
end

function generate_reward_func(
    type::String
    )::Function
    function_dict = Dict(
        "curv_exp" => curv_exp,
        "curv_lorentz" => curv_lorentz,
    )
    return function_dict[type]
end

function curv_exp(k::Float64; desired_curvature::Float64=1.0, kwargs...)::Float64
    deviation = (1 - k/desired_curvature)^2
    exp_factor = exp(-deviation)
    return exp_factor
end

function curv_lorentz(k::Float64; desired_curvature::Float64=1.0, kwargs...)::Float64
    deviation = (1 - k/desired_curvature)^2
    shape_factor = 1/(1 + deviation)
    return shape_factor
end

function circle_fit(
    positions::Matrix{Float64},
    )::Float64
    n = size(positions, 1)

    x0 = mean(positions[:, 1])
    y0 = mean(positions[:, 2])
    r0 = mean(sqrt.(sum(positions.^2, dims=2)))

    # Model: for each point, compute (x - x0)^2 + (y - y0)^2 - r^2
    model(xy, p) = (xy[:, 1] .- p[1]).^2 .+ (xy[:, 2] .- p[2]).^2 .- p[3]^2

    p0 = [x0, y0, r0]
    xy = hcat(positions[:, 1], positions[:, 2])
    fit = curve_fit(model, xy, zeros(n), p0)

    x, y, r = fit.param
    return r
end