using PyCall
py"""
from tensordict import TensorDict
import torch as tr
from torchrl.data import ReplayBuffer, PrioritizedReplayBuffer
from torchrl.data import LazyTensorStorage, PrioritizedSliceSampler, SliceSampler


class SingleAgentPrioritizedReplayBuffer(PrioritizedReplayBuffer):
    def __init__(self, size, batch_size, alpha, beta):
        super().__init__(
            storage=LazyTensorStorage(int(size)),
            batch_size=batch_size,
            alpha=alpha,
            beta=beta,
            )
        # Store initialization parameters for cloning
        self.size = size
        self.batch_size = batch_size
        self.alpha = alpha
        self.beta = beta

    def add_transition(self, obs, act, reward, next_obs, **kwargs):
        data = TensorDict({
            'obs': tr.tensor(obs).float().unsqueeze(0),
            'action': tr.tensor(act).float().unsqueeze(0),
            'reward': tr.tensor(reward).float().unsqueeze(0),
            'next_obs': tr.tensor(next_obs).float().unsqueeze(0),
            },
            batch_size=1,
        )
        self.extend(data)
        
    def clone(self):
        return SingleAgentPrioritizedReplayBuffer(self.size, self.batch_size, self.alpha, self.beta)


class SingleAgentReplayBuffer(ReplayBuffer):
    def __init__(self, size, batch_size):
        super().__init__(
            storage=LazyTensorStorage(int(size)),
            batch_size = batch_size
            )
        # Store initialization parameters for cloning
        self.size = size
        self.batch_size = batch_size

    def add_transition(self, obs, act, reward, next_obs, **kwargs):
        data = TensorDict({
            'obs': tr.tensor(obs).float().unsqueeze(0),
            'action': tr.tensor(act).float().unsqueeze(0),
            'reward': tr.tensor(reward).float().unsqueeze(0),
            'next_obs': tr.tensor(next_obs).float().unsqueeze(0)
            },
            batch_size=1,
        )
        self.extend(data)
        
    def clone(self):
        return SingleAgentReplayBuffer(self.size, self.batch_size)

# # Useful for RNNs
class SingleAgentSliceReplayBuffer(ReplayBuffer):
    def __init__(
            self, 
            size: int, 
            #num_slices: int,
            slice_len: int, 
            batch_size: int,
            mode ="default",
            **kwargs
            ):
        # Might be redundant, don't know how TorchRL handles this
        assert batch_size % slice_len == 0
        assert batch_size >=slice_len

        self.slice_len = slice_len
        self.batch_size = batch_size
        self.size = size
        self.mode = mode
        self.kwargs = kwargs

        if mode == "default":
            sampler=SliceSampler(
                # num_slices=num_slices,
                slice_len=slice_len
            )
        elif mode == 'prioritized':
            sampler=PrioritizedSliceSampler(
                max_capacity=size,
                alpha=kwargs['alpha'],
                beta=kwargs['beta'],
                # num_slices=num_slices,
                slice_len=slice_len,
            )
        else:
            raise ValueError(
                "Invalid type argument. Choose 'default' or 'prioritized'."
                )
        super().__init__(
            storage=LazyTensorStorage(int(size)),
            sampler=sampler,
            batch_size=batch_size
        )
    #ToDo: Having obs and next_obs stored in different ways when they are the same just offset by one is inefficient.
    def add_transition(self, obs, act, reward, next_obs, episode):
        data = TensorDict({
            'episode': episode,
            'obs': tr.tensor(obs).float().unsqueeze(0),
            'action': tr.tensor(act).float().unsqueeze(0),
            'reward': tr.tensor(reward).float().unsqueeze(0),
            'next_obs': tr.tensor(next_obs).float().unsqueeze(0),
            'next': TensorDict({'next': tr.tensor([False])}),
            },
            batch_size=1,
        )
        self.extend(data)
        
    def clone(self):
        return SingleAgentSliceReplayBuffer(
            self.size, 
            self.slice_len, 
            self.batch_size,
            self.mode,
            **self.kwargs
        )
"""

SingleAgentPrioritizedReplayBuffer = pyimport("__main__").SingleAgentPrioritizedReplayBuffer
SingleAgentReplayBuffer = pyimport("__main__").SingleAgentReplayBuffer
SingleAgentSliceReplayBuffer = pyimport("__main__").SingleAgentSliceReplayBuffer
