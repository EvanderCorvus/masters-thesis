using PyCall
# Define the Python class in a PyCall string
py"""
import torch as tr
import torch.nn as nn
from torch.distributions.normal import Normal
from copy import deepcopy
import numpy as np
import torch.nn.functional as F
from torchvision.ops import MLP
from tensordict import TensorDict
from ncps.torch import CfC, LTC
from ncps.wirings import AutoNCP

device = tr.device('cuda' if tr.cuda.is_available() else 'cpu')

def he_initialization_leaky_relu(m, negative_slope=0.01):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, a=negative_slope, nonlinearity='leaky_relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class Critic(nn.Module):
    def __init__(self, config: dict):
        super(Critic, self).__init__()
        hidden_dims = config['hidden_dims_critic'] + [1]
        self.net = MLP(
            config['obs_dim'] + config['action_dim'],
            hidden_dims,
            activation_layer=nn.LeakyReLU,
            norm_layer=nn.LayerNorm,
            #dropout=config['dropout_critic']
        )
        self.net.apply(he_initialization_leaky_relu)

    def forward(self, state, action):
        x = tr.cat([state, action], dim=1)
        return self.net(x)

class RecurrentCritic(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.rnn = LTC(
                config['obs_dim'] + config['action_dim'],
                AutoNCP(
                    np.sum(config['hidden_dims_critic'][:-1]), 
                    config['hidden_dims_critic'][-1]
                ),
                batch_first=True,
            )
        self.output = nn.Linear(config['hidden_dims_critic'][-1], 1)

    def forward(self, state, action):
        x = tr.cat([state, action], dim=-1)
        z, _ = self.rnn(x)
        return self.output(z[:, -1, :])


class TwinCritic(nn.Module):
    def __init__(self, CriticClass, config: dict):
        super(TwinCritic, self).__init__()
        self.critic1 = CriticClass(config)
        self.critic2 = CriticClass(config)

    def forward(self, state, action):
        q1 = self.critic1(state, action)
        q2 = self.critic2(state, action)
        return q1, q2


class SquashedGaussianActor(nn.Module):
    def __init__(self, config: dict, device):
        super(SquashedGaussianActor, self).__init__()
        self.act_scaling = tr.tensor(
            config['act_scaling'], 
            dtype=tr.float32).to(device)
        self.act_offset = tr.tensor(
            config['act_offset'], 
            dtype=tr.float32).to(device)
        self.net = MLP(
            config['obs_dim'],
            config['hidden_dims_actor'],
            norm_layer=nn.LayerNorm,
            activation_layer=nn.LeakyReLU,
            # dropout=config['dropout_actor']
        )
        self.net.apply(he_initialization_leaky_relu)

        self.mu_layer = nn.Linear(config['hidden_dims_actor'][-1], config['action_dim'])
        self.log_std_layer = nn.Linear(config['hidden_dims_actor'][-1], config['action_dim'])
        self.log_std_min = -2
        self.log_std_max = 20

    def forward(self, state, deterministic=False, with_logprob=False, **kwargs):
        assert not tr.isnan(state).any(), f"State contains NaNs"

        x = self.net(state)
        assert not tr.isnan(x).any(), f"x contains NaNs. State: {state}\n, x: {x}"

        mu = self.mu_layer(x)
        assert not tr.isnan(mu).any(), f"Mu contains NaNs"

        if deterministic:
            action = mu
            pi_action = self.act_scaling * tr.tanh(action) + self.act_offset
        else:
            log_std = self.log_std_layer(x)
            log_std = tr.clamp(log_std, self.log_std_min, self.log_std_max)
            std = tr.exp(log_std)
            action = mu + std * tr.randn_like(std)
            pi_action = self.act_scaling * tr.tanh(action) + self.act_offset
            assert not tr.isnan(pi_action).any(), f"Action contains NaNs: {action}, {pi_action}"

            if with_logprob:
                log_prob = Normal(mu, std).log_prob(action)
                log_prob -= (2 * (np.log(2) - action - F.softplus(-2 * action)))
                log_prob = log_prob.sum(dim=-1, keepdim=True) 
                log_prob -= tr.log(self.act_scaling).sum()
                
                return pi_action, log_prob

            else: return pi_action
            
        return pi_action


class RecurrentSquashedGaussianActor(nn.Module):
    def __init__(self, config: dict, device):
        super().__init__()
        self.act_scaling = tr.tensor(
            config['act_scaling'],
            dtype=tr.float32).to(device)

        self.net = LTC(
            config['obs_dim'],
            AutoNCP(np.sum(config['hidden_dims_actor'][:-1]), config['hidden_dims_actor'][-1])
        )

        self.mu_layer = nn.Linear(config['hidden_dims_actor'][-1], config['action_dim'])
        self.log_std_layer = nn.Linear(config['hidden_dims_actor'][-1], config['action_dim'])
        self.log_std_min = -2
        self.log_std_max = 20


    def forward(self, state, deterministic=False, with_logprob=False, return_sequence=False):
        assert not tr.isnan(state).any(), f"State contains NaNs"
        x, _ = self.net(state)
        assert not tr.isnan(x).any(), f"x contains NaNs with dtypes {x.dtype}, {state.dtype}"
        if not return_sequence: x = x[:, -1, :]
        mu = self.mu_layer(x)
        assert not tr.isnan(mu).any(), f"Mu contains NaNs"

        if deterministic:
            action = mu
            pi_action = self.act_scaling * tr.tanh(action)
        else:
            log_std = self.log_std_layer(x)
            log_std = tr.clamp(log_std, self.log_std_min, self.log_std_max)
            std = tr.exp(log_std)
            action = mu + std * tr.randn_like(std)
            pi_action = self.act_scaling * tr.tanh(action)
            assert not tr.isnan(pi_action).any(), f"Action contains NaNs: {action}, {pi_action}"

            if with_logprob:
                log_prob = Normal(mu, std).log_prob(action)
                log_prob -= (2 * (np.log(2) - action - F.softplus(-2 * action)))
                log_prob = log_prob.sum(dim=-1, keepdim=True)
                log_prob -= tr.log(self.act_scaling).sum()
                if return_sequence: log_prob = log_prob[:,-1,:]

                return pi_action, log_prob

            else:
                return pi_action

        return pi_action

class SoftActorCritic(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.entropy_coeff = tr.tensor(
            config['entropy_coeff'],
            requires_grad=False
        ).to(device)

        self.log_alpha = tr.log(self.entropy_coeff).to(device)
        self.target_entropy = -config['action_dim']
        self.entropy_lr = config['learning_rate_entropy']
        self.gamma = config['future_discount_factor']
        self.polyak_tau = config['polyak_tau']
        self.device = device
        self.loss = nn.MSELoss(reduction='none')
        self.grad_clip_critic = config["grad_clip_critic"]
        self.grad_clip_actor = config["grad_clip_actor"]
        self.config = config.copy()  # Store config for clone method

        if config['recurrent']:
            self.recurrent = True
            self.actor = RecurrentSquashedGaussianActor(config, device)
            self.critic = TwinCritic(RecurrentCritic, config)
            self.slice_len = config['slice_len']
            self.batch_size = config['batch_size']
        else:
            self.recurrent = False
            self.actor = SquashedGaussianActor(config, device)
            self.critic = TwinCritic(Critic, config)

        self.target_critic = deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad = False

        self.actor_optimizer = tr.optim.Adam(
            self.actor.parameters(),
            lr=config['learning_rate_actor']
            )
        self.critic_optimizer = tr.optim.Adam(
            self.critic.parameters(),
            lr=config['learning_rate_critic']
            )

        self.to(device)

    def act(self, obs, deterministic=True):
        with tr.no_grad():
            obs = tr.as_tensor(obs, dtype=tr.float32, device=self.device)
            action = self.actor(obs, deterministic=deterministic)
        return action.cpu().numpy()

    def get_action_dist_params(self, obs):
        with tr.no_grad():
            obs = tr.as_tensor(obs, dtype=tr.float32, device=self.device)
            if self.recurrent:
                x, _ = self.actor.net(obs)
                x = x[:, -1, :]
            else:
                x = self.actor.net(obs)
            
            mu = self.actor.mu_layer(x)
            log_std = self.actor.log_std_layer(x)
            log_std = tr.clamp(log_std, self.actor.log_std_min, self.actor.log_std_max)
            std = tr.exp(log_std)
        return mu.cpu().numpy(), std.cpu().numpy()

    def _update_target_network(self):
        with tr.no_grad():
            for p, p_target in zip(self.critic.parameters(), self.target_critic.parameters()):
                p_target.data.mul_(self.polyak_tau)
                p_target.data.add_((1 - self.polyak_tau) * p.data)

    def update(self, replay_buffer):
        sample, info = replay_buffer.sample(return_info=True)

        # Sample from the buffer
        if self.recurrent:
            state = sample['obs'].reshape(self.batch_size//self.slice_len, self.slice_len, -1).to(self.device)
            action = sample['action'].reshape(self.batch_size//self.slice_len, self.slice_len, -1).to(self.device)
            reward = sample['reward'].reshape(self.batch_size//self.slice_len, self.slice_len, -1).to(self.device)
            reward = reward[:, -1, :]
            next_state = sample['next_obs'].reshape(self.batch_size//self.slice_len, self.slice_len, -1).to(self.device)
        else:
            state = sample['obs'].to(self.device)
            action = sample['action'].to(self.device)
            reward = sample['reward'].to(self.device)
            next_state = sample['next_obs'].to(self.device)

        # Update the critic
        q1, q2 = self.critic(state, action)
        with tr.no_grad():
            next_action, log_prob = self.actor(next_state, with_logprob=True, return_sequence=True)
            # ToDo: How to handle next_action for rnn
            next_q1, next_q2 = self.target_critic(next_state, next_action)
            next_q = tr.min(next_q1, next_q2)

            assert next_q.shape == log_prob.shape, f"Next Q shape: {next_q.shape}, log_prob shape: {log_prob.shape}"
            assert next_q.shape == reward.shape, f"Next Q shape: {next_q.shape}, reward shape: {reward.shape}"

            target_q = reward + self.gamma*(next_q - self.entropy_coeff*log_prob)
        
        td_error_batch = self.loss(q1, target_q) + self.loss(q2, target_q)
        critic_loss = td_error_batch.mean()

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        tr.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip_critic)
        self.critic_optimizer.step()
        
        # Update the actor
        for p in self.critic.parameters():
            p.requires_grad = False

        proposed_action, log_prob = self.actor(state, with_logprob=True, return_sequence=True)
        
        q1, q2 = self.critic(state, proposed_action)
        q = tr.min(q1, q2)

        assert q.shape == log_prob.shape, f"Q shape: {q.shape}, log_prob shape: {log_prob.shape}"
        
        actor_loss = (self.entropy_coeff * log_prob - q).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        tr.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_actor)
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        # Update the target network
        self._update_target_network()

        # Update Entropy Coefficient by explicit gradient descent
        mean_log_prob = log_prob.detach().mean()
        entropy_update_step = self.entropy_lr*(mean_log_prob + self.target_entropy)
        self.log_alpha += entropy_update_step
        
        # Ensure entropy coefficient is positive
        self.entropy_coeff = self.log_alpha.exp()

        replay_buffer.update_priority(info["index"], td_error_batch.detach().cpu().numpy())
        
        return actor_loss.item(), critic_loss.item(), self.entropy_coeff.item()*mean_log_prob.item(), self.entropy_coeff.item()
    
    def save(self, path, i):
        tr.save(self, f"{path}/agent_{i}.pth")
    
    def add_attribute(self, name, value):
        setattr(self, name, value)
        
    def clone(self):
        # Create a fresh instance with the same config
        new_agent = SoftActorCritic(self.config)
        
        # Copy model weights instead of the entire model
        with tr.no_grad():
            # Copy actor weights
            for target_param, source_param in zip(new_agent.actor.parameters(), self.actor.parameters()):
                target_param.data.copy_(source_param.data)
                
            # Copy critic weights
            for target_param, source_param in zip(new_agent.critic.parameters(), self.critic.parameters()):
                target_param.data.copy_(source_param.data)
                
            # Copy target critic weights
            for target_param, source_param in zip(new_agent.target_critic.parameters(), self.target_critic.parameters()):
                target_param.data.copy_(source_param.data)
        
        # Copy scalar hyperparameters
        new_agent.entropy_coeff.data.copy_(self.entropy_coeff.data)
        new_agent.log_alpha.data.copy_(self.log_alpha.data)
                
        return new_agent


#CompiledSAC = tr.jit.script(SoftActorCritic)  # Compile the class for performance
"""

# Create an instance of the Python class

SoftActorCritic = pyimport("__main__").SoftActorCritic
#CompiledSAC = pyimport("__main__").CompiledSAC
