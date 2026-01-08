from RL_Implementations_Torch.utils.mlp import MLP
from RL_Implementations_Torch.utils.utils import dimensions

import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
import random
import os
from collections import deque

# if GPU is to be used
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)


class QFunc(MLP):
    def __init__(self, obs_dim, act_dim, hidden_sizes=[256, 256], hidden_activation='relu'):
        """
        Network as Q-Function aproximator
        Inputs:
        - obs_dim: dimension of observation space
        - num_act: number os discrete actions
        Outputs:
        - Neural network with observation as inputs and values for each action as outputs
        """
        super().__init__(obs_dim, act_dim, hidden_sizes, hidden_activation)



class DQN():
    def __init__(self, env, hidden_sizes = [64, 64], hidden_activation = 'relu', lr=3e-4, gamma=0.99, tau=1.0,
                 eps_end=0.0, eps_start=0.9, eps_decay=2500, linear_eps=False, replay_size=30000, update_after=1000,
                 update_every=1, gradient_steps=-1, target_update_freq=100, batch_size=100, device=device):
        """
        DQN class
        Inputs:
        - tau: polyak parameter for target net weights update (1.0 = hard update)
        - eps_start: initial epsilon
        - eps_end: final epsilon
        - eps_decay: step number at which the final epsilon is reached (linear decay)
        - replay_size: maximum size of replay buffer
        - update_after: minimum number of experience before starting to update gradient
        - update_every: number of env steps before model update
        - gradient_steps: number of gradient updates for every model update (-1 means update for however long "update_every" is)
        - target_update_freq: number of timesteps before updating the target network
        - batch_size: batch size of env updates for updating the Q-Network
        """
        self.env = env
        self.gamma = gamma
        self.tau = tau

        self.eps_end = eps_end
        self.eps_start = eps_start
        self.eps_decay = eps_decay
        self.linear_eps = linear_eps

        self.update_after = update_after
        self.update_every = update_every
        if gradient_steps == -1:
            self.gradient_steps = self.update_every
        else:
            self.gradient_steps = gradient_steps     

        self.batch_size = batch_size

        self.target_update_freq = target_update_freq

        self.obs_dim, self.act_dim, cont = dimensions(env)
        assert not cont, "Action space should be discrete"

        # Main Q-network
        self.q = QFunc(self.obs_dim, self.act_dim, hidden_sizes, hidden_activation).to(device)

        # Target network for stabilized Q-learning
        self.q_target = QFunc(self.obs_dim, self.act_dim, hidden_sizes, hidden_activation).to(device)

        # Initialize target with same weights
        self.q_target.load_state_dict(self.q.state_dict())

        # Freeze target network with respect to optimizers (only update via copy)
        for p in self.q_target.parameters():
            p.requires_grad = False

        self.q_optimizer = optim.Adam(self.q.parameters(),lr=lr, amsgrad=True)

        # Replay buffer
        self.batch_obs = deque(maxlen=replay_size)
        self.batch_act = deque(maxlen=replay_size)
        self.batch_rew = deque(maxlen=replay_size)
        self.batch_done= deque(maxlen=replay_size)
        self.batch_obs2= deque(maxlen=replay_size)

        # Total steps counter, for epsilon decay, and updating frequency
        self.t = 0
        self.updates = 0


    def select_action(self, obs):
        if self.linear_eps:
            if self.t > self.eps_decay:
                epsilon = self.eps_end
            else:
                epsilon = self.eps_start + (self.eps_end - self.eps_start) / self.eps_decay * self.t # linearly
        else:
            epsilon = self.eps_end + (self.eps_start - self.eps_end) * np.exp(-1.0 * self.t / self.eps_decay) # exponentially

        # select action, epsilon-greedy
        if np.random.rand() > epsilon:
            with torch.no_grad():
                q_values = self.q(obs) # (batch, act) or (act,) if batch = 1
                act = q_values.max(dim=-1).indices.cpu().item()
        else:
            act = np.random.randint(self.act_dim)

        return act


    def compute_loss(self, batch_idx):
        batch_obs = torch.tensor(np.array(self.batch_obs)[batch_idx], dtype=torch.float32, device=device)
        batch_act = torch.tensor(np.array(self.batch_act)[batch_idx], dtype=torch.int64, device=device).unsqueeze(-1)
        batch_rew = torch.tensor(np.array(self.batch_rew)[batch_idx], dtype=torch.float32, device=device)
        batch_done= torch.tensor(np.array(self.batch_done)[batch_idx].astype(np.int64), dtype=torch.int64, device=device)
        batch_obs2= torch.tensor(np.array(self.batch_obs2)[batch_idx], dtype=torch.float32, device=device)

        # Get q values
        # gather() selects the value at specified index
        # squeeze() turns (batch, 1) to (batch,)
        q_values = self.q(batch_obs).gather(dim=1, index=batch_act).squeeze(-1)

        # Get target
        with torch.no_grad():
            # Use target network to compute next-state values
            q_next_values = self.q_target(batch_obs2).max(dim=-1).values

        target = batch_rew + self.gamma * (1 - batch_done) * q_next_values

        # Compute loss
        criterion = nn.HuberLoss()
        loss = criterion(q_values, target)

        return loss


    def train_one_epoch(self, steps_per_epoch=5000, max_ep_len=1000, render=False):
        # For statistics
        batch_rets, batch_lens = [], []
        avg_loss = 0.0
        updates = 0

        # Reset environment
        obs, _ = self.env.reset()
        done = False
        ep_rews = []

        for i in range(steps_per_epoch):
            """
            Collect experience
            """
            # render first epsisode only
            if len(batch_rets)==0 and render:
                self.env.render()

            # save obs
            try:
                self.batch_obs.append(obs.copy())
            except:
                # when obs is an integer -> reshape to 1D array
                obs = np.array(obs).reshape((1,))
                self.batch_obs.append(obs.copy())

            # select action, epsilon-greedy
            act = self.select_action(torch.tensor(obs, dtype=torch.float32, device=device))
            
            # Act in the environment
            obs, rew, terminated, truncated, _ = self.env.step(act)
            done = terminated or len(ep_rews) == max_ep_len-1

            # save next obs
            try:
                self.batch_obs2.append(obs.copy())
            except:
                # when obs is an integer -> reshape to 1D array
                obs = np.array(obs).reshape((1,))
                self.batch_obs2.append(obs.copy())

            # save acts, rews, done to replay buffer
            self.batch_act.append(act)
            self.batch_rew.append(rew)
            self.batch_done.append(terminated)

            # For episode statistics
            ep_rews.append(rew)

            # Handling episode finish
            if done or i==steps_per_epoch-1:
                # Record statistics
                ep_ret, ep_len = sum(ep_rews), len(ep_rews)
                batch_rets.append(ep_ret)
                batch_lens.append(ep_len)

                # Reset environment
                obs, _ = self.env.reset()
                done = False
                ep_rews = []

            # Increment time steps
            self.t += 1

            """
            Learning
            """
            # start learning after some amount of environment interaction
            if self.t >= self.update_after and self.t % self.update_every == 0:
                # number of update steps
                for step in range(self.gradient_steps):
                    self.updates += 1
                    updates += 1
                    # Choose unique batch elements
                    batch_size = min(self.batch_size, self.t)
                    batch_idx = random.sample(range(len(self.batch_act)), batch_size)

                    # gradient descent
                    self.q_optimizer.zero_grad()
                    loss = self.compute_loss(batch_idx)
                    loss.backward()
                    # Clip gradient in-place
                    torch.nn.utils.clip_grad_value_(self.q.parameters(), 100)
                    self.q_optimizer.step()

                    # update target network periodically
                    if self.updates % self.target_update_freq == 0:
                        # Soft update of the target network's weights
                        # θ′ ← tau*θ + (1−tau)θ′
                        target_net_state_dict = self.q_target.state_dict()
                        q_net_state_dict = self.q.state_dict()
                        for key in q_net_state_dict:
                            target_net_state_dict[key] = q_net_state_dict[key]*self.tau + target_net_state_dict[key]*(1-self.tau)
                        self.q_target.load_state_dict(target_net_state_dict)

                    avg_loss += loss.detach().item()
            
        # average loss over update steps
        avg_loss = avg_loss / updates if updates != 0 else 0.0

        return avg_loss, batch_rets, batch_lens


    def train(self, epoch=100, steps_per_epoch=5000, max_ep_len=1000, render=False):
        for i in range(epoch):
            loss, batch_rets, batch_lens = self.train_one_epoch(steps_per_epoch, max_ep_len, render)
            print('epoch: %3d \t loss: %.3f \t return: %.3f \t ep_len: %.3f'%
                (i, loss, np.mean(batch_rets) if len(batch_rets)>0 else 0.0, np.mean(batch_lens) if len(batch_lens)>0 else 0.0))

        print("Training done!")
        self.env.close()


    def save_model(self, dir, name):
        # Ensure the target directory exists (create if it doesn't)
        os.makedirs(dir, exist_ok=True)

        torch.save(self.q.state_dict(), dir + name)
        print(f'Model saved to {dir}')


    def load_model(self, dir, name):
        self.q.load_state_dict(torch.load(dir + name))
        print(f'{name} model loaded from {dir}')
