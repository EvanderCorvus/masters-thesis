using DotEnv
using OrderedCollections
using JSON

include("config.jl")
include("utils.jl")

DotEnv.load!(ENV["DOTENV_PATH"])
experiments_path = ENV["exp_path"]
tmp_path = ENV["tmp_path"]
configs_dir = ENV["configs_dir"]
args = parse_commandline()
@assert !isnothing(args["reward_subtype"])

config_path = configs_dir * string(args["reward_subtype"]) * ".json"
# config = JSON.parsefile(config_path)
config = JSON.parsefile(config_path, dicttype=OrderedDict)
config["reward_type"] = args["reward_type"]
config["reward_subtype"] = args["reward_subtype"]

if !isnothing(args["vision_range"])
config["vision_range"] = args["vision_range"]
end
if !isnothing(args["n_leaders"])
config["n_leaders"] = args["n_leaders"]
end

cfg = parse_cfg(config)
log_path = experiments_path * cfg.reward_type*"/"
if !isdir(log_path)
mkdir(log_path)
end
log_path = log_path * string(cfg.reward_subtype) * "/"
if !isdir(log_path)
mkdir(log_path)
end
if !isnothing(args["exp_id"])
    exp_id = args["exp_id"]
else
    exp_id = count_directories(log_path) + 1
end

log_path = log_path * string(exp_id) * "/"
mkdir(log_path)

open(log_path * "config.json", "w") do f
    JSON.print(f, config, 4)
end