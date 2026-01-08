from RL_Implementations_Torch.utils.mlp import MLP
from RL_Implementations_Torch.utils.utils import dimensions

import torch
import torch.optim as optim
import torch.nn as nn
import torch.distributions as distributions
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
    def __init__(self, obs_dim, act_dim, hidden_sizes=[64, 64], hidden_activation='relu'):
        """
        Network as Q-Function aproximator
        Inputs:
        - obs_dim: dimension of observation space
        - num_act: number os discrete actions
        Outputs:
        - Neural network with observation and action as input and value as output
        """
        super().__init__(obs_dim+act_dim, 1, hidden_sizes, hidden_activation)
    
    def forward(self, obs, act):
        q = self.net(torch.cat([obs, act], dim=-1))
        # Critical to ensure Q has right shape. (batch, 1) -> (batch,)
        return torch.squeeze(q, -1)


class DDPG_Actor(MLP):
    """
    Deterministic policy - clamps action by tanh activation
    """
    def __init__(self, input_dim, output_dim, act_limit, hidden_sizes=[64, 64], hidden_activation='tanh'):
        super().__init__(input_dim, output_dim, hidden_sizes, hidden_activation, output_activation="tanh")
        self.act_limit = act_limit

    def forward(self, obs):
        return self.act_limit * self.net(obs)
    

class DDPG():
    def __init__(self, env, hidden_sizes = [64, 64], pi_lr=3e-4, q_lr=1e-3, gamma=0.99, tau=0.005, 
                 act_noise=0.15, replay_size=30000, start_steps=1000, update_after=1000, update_every=1,
                 gradient_steps=-1, target_update_freq=1, batch_size=100, device=device):
        """
        DDPG class
        Inputs:
        - tau: polyak parameter for target net weights update (1.0 = hard update)
        - act_noise: Gaussian std for noise to action, encourages exploration
        - replay_size: maximum size of replay buffer
        - start_steps: number of steps for running random action selection before real policy, helps with exploration
        - update_after: minimum number of experience before starting to update gradient
        - update_every: number of env steps before model update
        - gradient_steps: number of gradient updates for every model update (-1 means update for however long "update_every" is)
        - target_update_freq: number of timesteps before updating the target network
        - batch_size: batch size of env updates for updating the Q-Network
        """
        self.env = env
        self.gamma = gamma
        self.tau = tau
        self.act_noise = act_noise
        self.device = device

        self.start_steps = start_steps
        self.update_after = update_after
        self.update_every = update_every
        if gradient_steps == -1:
            self.gradient_steps = self.update_every
        else:
            self.gradient_steps = gradient_steps     

        self.batch_size = batch_size

        self.target_update_freq = target_update_freq

        self.obs_dim, self.act_dim, cont = dimensions(env)
        assert cont, "Action space should be continuous"

        # Get action limits - assume all limits are the same
        self.a_high = env.action_space.high[0]
        self.a_low = env.action_space.low[0]

        # Q-network and target
        self.q = QFunc(self.obs_dim, self.act_dim, hidden_sizes).to(device)
        self.q_optimizer = optim.Adam(self.q.parameters(), lr=q_lr)

        self.q_target = QFunc(self.obs_dim, self.act_dim, hidden_sizes).to(device)
        self.q_target.load_state_dict(self.q.state_dict()) # Initialize target with same weights
        # Freeze target network with respect to optimizers (only update via copy)
        for p in self.q_target.parameters():
            p.requires_grad = False

        # Policy network and target
        self.pi = DDPG_Actor(self.obs_dim, self.act_dim, self.a_high, hidden_sizes).to(device)
        self.pi_optimizer = optim.Adam(self.pi.parameters(), lr=pi_lr)

        self.pi_target = DDPG_Actor(self.obs_dim, self.act_dim, self.a_high, hidden_sizes).to(device)
        self.pi_target.load_state_dict(self.pi.state_dict()) # Initialize target with same weights
        # Freeze target network with respect to optimizers (only update via copy)
        for p in self.pi_target.parameters():
            p.requires_grad = False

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
        with torch.no_grad():
            noisy_act = self.pi(obs) + self.act_noise * torch.randn(self.act_dim, device=self.device)
            act = torch.clamp(noisy_act, self.a_low, self.a_high)

        return act.cpu().numpy()


    def compute_q_loss(self, batch_idx):
        batch_obs = torch.tensor(np.array(self.batch_obs)[batch_idx], dtype=torch.float32, device=self.device)
        batch_act = torch.tensor(np.array(self.batch_act)[batch_idx], dtype=torch.float32, device=self.device)
        batch_rew = torch.tensor(np.array(self.batch_rew)[batch_idx], dtype=torch.float32, device=self.device)
        batch_done= torch.tensor(np.array(self.batch_done)[batch_idx].astype(np.int64), dtype=torch.int64, device=self.device)
        batch_obs2= torch.tensor(np.array(self.batch_obs2)[batch_idx], dtype=torch.float32, device=self.device)

        # Get q values
        q_values = self.q(batch_obs, batch_act)

        # Get target
        with torch.no_grad():
            # Use pi target to get next action
            batch_act2 = self.pi_target(batch_obs2)
            # Use q target to compute next-state values
            q_next_values = self.q_target(batch_obs2, batch_act2)

        target = batch_rew + self.gamma * (1 - batch_done) * q_next_values

        # Compute loss
        # Huber loss acts as MSE for small error
        # and MAE for large error - less sensitive to outlier
        criterion = nn.HuberLoss()
        loss = criterion(q_values, target)

        return loss


    def compute_pi_loss(self, batch_idx):
        batch_obs = torch.tensor(np.array(self.batch_obs)[batch_idx], dtype=torch.float32, device=self.device)
        policy_act = self.pi(batch_obs) # get action from policy

        q_values = self.q(batch_obs, policy_act) # get q values

        loss = -q_values.mean() # negative for gradient ascent


        return loss
    

    def train_one_epoch(self, steps_per_epoch=5000, max_ep_len=1000, render=False):
        # For statistics
        batch_rets, batch_lens = [], []
        avg_loss_q = 0.0
        avg_loss_pi = 0.0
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

            # select action
            if self.t < self.start_steps:
                act = self.env.action_space.sample()
            else:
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
                    updates += 1
                    self.updates += 1
                    # Choose unique batch elements
                    batch_size = min(self.batch_size, self.t)
                    batch_idx = random.sample(range(len(self.batch_act)), batch_size)

                    """Q-network learning"""
                    self.q_optimizer.zero_grad()
                    q_loss = self.compute_q_loss(batch_idx)
                    q_loss.backward()
                    # Clip gradient in-place
                    # torch.nn.utils.clip_grad_value_(self.q.parameters(), 100)
                    self.q_optimizer.step()

                    """Policy network learning"""
                    self.pi_optimizer.zero_grad()
                    # Freeze Q network - for its gradient not to be propagated
                    for p in self.q.parameters():
                        p.requires_grad = False
                    # Compute pi loss
                    pi_loss = self.compute_pi_loss(batch_idx)
                    pi_loss.backward()
                    self.pi_optimizer.step()
                    # Unfreeze Q network
                    for p in self.q.parameters():
                        p.requires_grad = True

                    """Update target networks"""
                    if self.updates % self.target_update_freq == 0:
                        # Soft update of the target network's weights
                        # θ′ ← tau*θ + (1−tau)θ′

                        # Q target
                        target_q_net_state_dict = self.q_target.state_dict()
                        q_net_state_dict = self.q.state_dict()
                        for key in q_net_state_dict:
                            target_q_net_state_dict[key] = q_net_state_dict[key]*self.tau + target_q_net_state_dict[key]*(1-self.tau)
                        self.q_target.load_state_dict(target_q_net_state_dict)

                        # Policy target
                        target_pi_net_state_dict = self.pi_target.state_dict()
                        pi_net_state_dict = self.pi.state_dict()
                        for key in pi_net_state_dict:
                            target_pi_net_state_dict[key] = pi_net_state_dict[key]*self.tau + target_pi_net_state_dict[key]*(1-self.tau)
                        self.pi_target.load_state_dict(target_pi_net_state_dict)

                    avg_loss_q += q_loss.detach().item()
                    avg_loss_pi += pi_loss.detach().item()
            
        # average loss over update steps
        avg_loss_q = avg_loss_q / updates if updates != 0 else 0.0
        avg_loss_pi = avg_loss_pi / updates if updates != 0 else 0.0

        return avg_loss_q, avg_loss_pi, batch_rets, batch_lens


    def train(self, epoch=100, steps_per_epoch=5000, max_ep_len=1000, render=False):
        for i in range(epoch):
            loss_q, loss_pi, batch_rets, batch_lens = self.train_one_epoch(steps_per_epoch, max_ep_len, render)
            print('epoch: %3d \t q loss: %.3f \t pi loss: %.3f \t return: %.3f \t ep_len: %.3f'%
                (i, loss_q, loss_pi, np.mean(batch_rets) if len(batch_rets)>0 else 0.0, np.mean(batch_lens) if len(batch_lens)>0 else 0.0))

        print("Training done!")
        self.env.close()


    def save_model(self, dir, name):
        # Ensure the target directory exists (create if it doesn't)
        os.makedirs(dir, exist_ok=True)

        torch.save(self.q.state_dict(), dir + "critic_" + name)
        torch.save(self.pi.state_dict(), dir + "actor_" + name)
        print(f'Model saved to {dir}')


    def load_model(self, dir, name):
        self.q.load_state_dict(torch.load(dir + "critic_" + name))
        self.pi.load_state_dict(torch.load(dir + "actor_" + name))
        print(f'{name} model loaded from {dir}')
