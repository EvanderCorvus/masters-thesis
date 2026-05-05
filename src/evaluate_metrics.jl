using JSON
using PyCall
torch = pyimport("torch")
using CSV
using DataFrames
using OrderedCollections
using Statistics
using ArgParse
using DotEnv

include("agents.jl")
include("pyagents.jl")
include("utils.jl")
include("config.jl")

function parse_eval_arguments()
    s = ArgParseSettings(description="Evaluate Sample Efficiency and Joint Action Divergence")
    @add_arg_table! s begin
        "--exp_id", "-e"
            arg_type = String
            required = true
            help = "Experiment ID"
        "--reward_type", "-r"
            arg_type = String
            required = true
            help = "Reward Type"
            default = "moment_of_inertia"
        "--reward_subtype", "-s"
            arg_type = String
            required = true
            help = "Reward Subtype"
        "--output_dir", "-o"
            arg_type = String
            default = ""
            help = "Output subdirectory name"
        "--threshold", "-t"
            arg_type = Float64
            default = 0.75
            help = "Average return threshold for Sample Efficiency"
    end
    return parse_args(s)
end

function main()
    DotEnv.load!(haskey(ENV, "DOTENV_PATH") ? ENV["DOTENV_PATH"] : ".env")
    experiments_path = ENV["exp_path"]
    args = parse_eval_arguments()
    
    exp_id = args["exp_id"]
    base_parts = (
      experiments_path,
      args["reward_type"],
      args["reward_subtype"],
    )
    
    # Try the full directory layout first; fall back to the shorter one on error
    log_path = try
      joinpath(base_parts..., args["output_dir"], exp_id)
    catch
      joinpath(base_parts..., string(exp_id))
    end
    
    if !isdir(log_path)
        log_path = joinpath(base_parts..., string(exp_id))
    end

    config = JSON.parsefile(joinpath(log_path, "config.json"), dicttype=OrderedDict)
    cfg = parse_cfg(config)

    # ----------------------------------------------------
    # 1. Sample Efficiency
    # ----------------------------------------------------
    train_csv_path = joinpath(log_path, "train_data.csv")
    sample_efficiency = -1
    if isfile(train_csv_path)
        df_train = CSV.read(train_csv_path, DataFrame)
        
        # Determine episode bounds using configuration
        rows_per_episode = cfg.n_steps * cfg.n_leaders
        
        # Calculate episode directly from row index, ensuring robust grouping
        # (This matches Python's reshape(-1, n_leaders) logic)
        df_train[!, :episode] = [(i - 1) ÷ rows_per_episode + 1 for i in 1:nrow(df_train)]
        
        # Find first episode where cumulative reward > target
        n_episodes = cfg.n_episodes
        for episode_num in 1:n_episodes
            ep_data = df_train[df_train.episode .== episode_num, :]
            if nrow(ep_data) == 0
                continue
            end
            cumulative_return = mean(ep_data.prev_reward) * cfg.n_steps
            target_return = cfg.reward_scale * args["threshold"] * cfg.n_steps
            if cumulative_return > target_return
                sample_efficiency = episode_num
                break
            end
        end
        status_msg = sample_efficiency == -1 ? "Did not reach threshold" : string(sample_efficiency)
        println("Sample Efficiency (Episodes to reach threshold $(args["threshold"])): ", status_msg)
    else
        println("train_data.csv not found. Skipping sample efficiency.")
    end

    # ----------------------------------------------------
    # 2. Joint Action Divergence
    # ----------------------------------------------------
    # Load all agents
    n_leaders = cfg.n_leaders
    leaders = []
    for i in 1:n_leaders
        agent_path = joinpath(log_path, "agents", "agent_$(i).pth")
        if isfile(agent_path)
            push!(leaders, torch.load(agent_path))
        end
    end

    divergence = NaN
    if length(leaders) < 2
        println("Not enough agents loaded to compute divergence. Found $(length(leaders)) agents.")
    else
        test_csv_path = joinpath(log_path, "test_data.csv")
        if isfile(test_csv_path)
            df_test = CSV.read(test_csv_path, DataFrame)
            
            # Parse prev_obs string/array
            parse_obs(x) = x isa String ? parse.(Float64, split(replace(x, r"\[|\]" => ""), ",")) : x
            obs_list = [parse_obs(row.prev_obs) for row in eachrow(df_test) if !ismissing(row.prev_obs) && string(row.prev_obs) != ""]
            
            if isempty(obs_list)
                println("No valid observations found in test_data.csv")
            else
                # Stack to matrix
                obs_matrix = reduce(hcat, obs_list)'
                n_samples = min(50000, size(obs_matrix, 1))
                # Uniformly sample up to 50000 observations to compute the divergence
                indices = rand(1:size(obs_matrix, 1), n_samples)
                obs_batch = obs_matrix[indices, :]
                
                # Get normal distribution parameters (before squashing) for each agent
                dist_params = []
                for agent in leaders
                    # Use the new python method to get mu and std cleanly inside python
                    mu, std = agent.get_action_dist_params(obs_batch)
                    push!(dist_params, (mu, std))
                end
                
                # Compute Pairwise Symmetric KL Divergence
                kl_divs = Float64[]
                
                # Helper for analytical KL divergence between diagonal multivariate Normals
                function gaussian_kl(mu1, std1, mu2, std2)
                    # KL(N1 || N2) = log(std2/std1) + (std1^2 + (mu1-mu2)^2) / (2*std2^2) - 0.5
                    kl_batch = log.(std2 ./ std1) .+ (std1.^2 .+ (mu1 .- mu2).^2) ./ (2 .* std2.^2) .- 0.5
                    # Mean over batch and sum over action dimension (same as original code)
                    return mean(sum(kl_batch, dims=2))
                end

                for i in 1:length(leaders)
                    for j in (i+1):length(leaders)
                        mu_i, std_i = dist_params[i]
                        mu_j, std_j = dist_params[j]
                        
                        # In standard settings, continuous KL is computed analytically
                        kl_forward = gaussian_kl(mu_i, std_i, mu_j, std_j)
                        kl_backward = gaussian_kl(mu_j, std_j, mu_i, std_i)
                        
                        sym_kl = (kl_forward + kl_backward) / 2.0
                        push!(kl_divs, sym_kl)
                    end
                end
                
                divergence = mean(kl_divs)
                println("Joint Action Divergence (Average Symmetric KL): ", divergence)
            end
        else
            println("test_data.csv not found. Cannot evaluate divergence without state samples.")
        end
    end

    # ----------------------------------------------------
    # 3. Save Summary Record
    # ----------------------------------------------------
    summary_path = joinpath(log_path, "evaluation_summary.csv")
    df_summary = DataFrame(
        ExpID = [exp_id],
        RewardType = [args["reward_type"]],
        RewardSubtype = [args["reward_subtype"]],
        SampleEfficiency = [sample_efficiency],
        JointActionDivergence = [divergence],
        Threshold = [args["threshold"]]
    )
    
    if isfile(summary_path)
        CSV.write(summary_path, df_summary; append=true)
    else
        CSV.write(summary_path, df_summary)
    end
    println("Saved evaluation metrics to ", summary_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
