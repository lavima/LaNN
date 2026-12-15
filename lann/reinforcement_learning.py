import ale_py
import numpy as np
import gymnasium as gym

from collections import namedtuple
from gymnasium.wrappers import ResizeObservation, GrayscaleObservation, FrameStackObservation

gym.register_envs(ale_py)

"""Replay represents a transition from one state to another. It is implemented as a 
named tuple with five fields.

Args:
    state: The current state 
    action: The chosen action
    next_state: The resulting state
    reward: The reward achieved from the transition
    done: Whether or not the transition resulted in either a termination (or truncation if 
        RLTrainer is initialized with reward_when_truncted)
"""
Replay = namedtuple('Replay', ['state', 'action', 'next_state', 'reward', 'done'])

def make_env(id:str, resolution=(84, 84), color=False, stack_size=4):
    environment = gym.make(id)
    environment = ResizeObservation(environment, resolution)
    if not color:
        environment = GrayscaleObservation(environment)
    if stack_size>1:
        environment = FrameStackObservation(environment, stack_size)
    print(f'Created environment for {id}')
    return environment

"""ReplayBuffer is a circular numpy array for storing game states.
Arguments:
    capacity: The maximum number of game states to store
    frame_shape: The shape of each game frame
    stack_size: The number of frames to stack in game state
    frame_dtype: The dtype to use to store each game frame
    seed: The random seed to use for sampling
"""
class ReplayBuffer:
    def __init__(self, capacity, frame_shape, stack_size=4, frame_dtype=np.uint8, seed=0):
        if capacity <= stack_size:
            raise ValueError(f'capacity must be bigger than stack_size: {capacity}<={stack_size}')
        self.capacity = capacity
        self.stack_size = stack_size

        self.frames = np.empty((capacity, *frame_shape), dtype=frame_dtype)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.first = np.zeros(capacity, dtype=bool)
        self.valid = np.zeros(capacity, dtype=bool)

        self.pos = -1
        self.size = 0
        self.num_transitions = 0

        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.num_transitions

    """Write a frame to the buffer. This ensures that all variables used for boundary 
    checking are updated appropriatly.
    Arguments:
        frame: The frame to write to the buffer
        first: A boolean to indicate if the frame is the start of an episode"""
    def _write_frame(self, frame, first):
        self.pos = (self.pos + 1) % self.capacity

        # If the new position previously was a valid start of transition, it is set to false 
        # and the number of transitions is decreased
        if self.valid[self.pos]:
            self.valid[self.pos] = False
            self.num_transitions -= 1

        self.frames[self.pos] = frame
        self.first[self.pos] = first
        self.size = min(self.size + 1, self.capacity)

    def _stack(self, indices):
        stack_indices = np.arange(self.stack_size)

        # Convert the indices to a two-dimensional array where each row represents a 
        # window i.e. [[i-(stack_size-1), i-(stack_size-2), ..., i], ...].
        # 1darray[:, None] + 1darray2 uses broadcasting to get a two-dimensional array of shape (\1darray\, \1darray2\)
        windows = (indices[:, None] + stack_indices - (self.stack_size - 1)) % self.capacity
        # Find the positions of the last start of episodes in each window, if present
        last_start = np.where(self.first[windows], stack_indices, 0).max(axis=1)
        # Sample from window so that frames indices before any start of episodes are truncated to the first episode
        windows = np.take_along_axis(windows, np.maximum(stack_indices, last_start[:, None]), axis=1)

        return self.frames[windows]

    def _current_state(self):
        # Make the returned stack unaffected by overwrites
        return self._stack(np.array([self.pos]))[0]

    def _is_valid(self, indices):
        is_valid = self.valid[indices].copy()

        if self.size == self.capacity:
            # Remove the indices that are corrupted by the overwrites
            offset = (indices - self.pos) % self.capacity
            is_valid &= ~((offset >= 1) & (offset <= self.stack_size - 1))

        return is_valid

    """Start a new episode by adding the initial frame"""
    def start_episode(self, frame):
        self._write_frame(frame, first=True)
        return self._current_state()

    def add_step(self, action, reward, done, next_frame):
        i = self.pos
        
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        self.valid[i] = True

        self.num_transitions += 1
        self._write_frame(next_frame, first=False)

        return self._current_state()

    def sample(self, sample_size):
        if self.num_transitions == 0:
            raise ValueError('The buffer is empty')

        chosen = np.empty(0, dtype=np.int64)
        while len(chosen) < sample_size:
            candidates = self.rng.integers(0, self.size, size=2*sample_size)
            chosen = np.concatenate([chosen, candidates[self._is_valid(candidates)]])
        indices = chosen[:sample_size]

        return Replay(self._stack(indices),
                      self.actions[indices], 
                      self._stack((indices + 1) % self.capacity), 
                      self.rewards[indices], 
                      self.dones[indices])

