using TensorBoardLogger
using Logging
using JSON
using DotEnv
using Base.Threads
using BenchmarkTools
using Profile
using Statistics
using PyCall
using LsqFit

include("agents.jl")
include("utils.jl")
include("pyagents.jl")
torch = pyimport("torch")
include("reward.jl")
# pushfirst!(pyimport("sys")."path", "/homes/physik/weinmann/juliaagents/src")
# pymodule = pyimport("models")


positions = [[-1.0 0.0]; 
            [1.0 0.0];
            [0.0 -1.0];
            [0.0 1.0]
]
println(size(positions))
r = circle_fit(positions)
@info "Circle fit radius: $r"
@info "Circle fit curvature: $(1/r)"