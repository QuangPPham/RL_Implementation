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


class TD3_Actor(MLP):
    """
    Deterministic policy - clamps action by tanh activation
    """
    def __init__(self, input_dim, output_dim, act_limit, hidden_sizes=[64, 64], hidden_activation='tanh'):
        super().__init__(input_dim, output_dim, hidden_sizes, hidden_activation, output_activation="tanh")
        self.act_limit = act_limit

    def forward(self, obs):
        return self.act_limit * self.net(obs)
    

class TD3():
    def __init__(self, env, hidden_sizes = [64, 64], pi_lr=3e-4, q_lr=1e-3, gamma=0.99, tau=0.005, act_noise=0.1,
                 target_noise=0.2, noise_clip=0.5, replay_size=30000, start_steps=1000, update_after=1000,
                 update_every=1, gradient_steps=-1, policy_delay=2, batch_size=100, device=device):
        """
        TD3 class
        Inputs:
        - tau: polyak parameter for target net weights update (1.0 = hard update)
        - act_noise: Gaussian std for noise to action selected by the main policy, encourages exploration
        - target_noise: Gaussian std for noise to action selected by the target policy, avoid errors in Q function
        - noise_clip: threshold for noise added to the target policy
        - replay_size: maximum size of replay buffer
        - start_steps: number of steps for running random action selection before real policy, helps with exploration
        - update_after: minimum number of experience before starting to update gradient
        - update_every: number of env steps before model update
        - gradient_steps: number of gradient updates for every model update (-1 means update for however long "update_every" is)
        - policy_delay: number of main Q networks update before updating the policy and target networks
        - batch_size: batch size of env updates for updating the Q-Network
        """
        self.env = env
        self.gamma = gamma
        self.tau = tau
        self.act_noise = act_noise
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        self.device = device

        self.start_steps = start_steps
        self.update_after = update_after
        self.update_every = update_every
        if gradient_steps == -1:
            self.gradient_steps = self.update_every
        else:
            self.gradient_steps = gradient_steps     

        self.batch_size = batch_size

        self.policy_delay = policy_delay

        self.obs_dim, self.act_dim, cont = dimensions(env)
        assert cont, "Action space should be continuous"

        # Get action limits - assume all limits are the same - IMPORTANT
        self.a_high = env.action_space.high[0]
        self.a_low = env.action_space.low[0]

        # 1st Q-network and target
        self.q1 = QFunc(self.obs_dim, self.act_dim, hidden_sizes).to(device)
        self.q1_optimizer = optim.Adam(self.q1.parameters(), lr=q_lr)

        self.q1_target = QFunc(self.obs_dim, self.act_dim, hidden_sizes).to(device)
        self.q1_target.load_state_dict(self.q1.state_dict()) # Initialize target with same weights
        # Freeze target network with respect to optimizers (only update via copy)
        for p in self.q1_target.parameters():
            p.requires_grad = False

        # 2nd Q-network and target
        self.q2 = QFunc(self.obs_dim, self.act_dim, hidden_sizes).to(device)
        self.q2_optimizer = optim.Adam(self.q2.parameters(), lr=q_lr)

        self.q2_target = QFunc(self.obs_dim, self.act_dim, hidden_sizes).to(device)
        self.q2_target.load_state_dict(self.q2.state_dict()) # Initialize target with same weights
        # Freeze target network with respect to optimizers (only update via copy)
        for p in self.q2_target.parameters():
            p.requires_grad = False

        # Policy network and target
        self.pi = TD3_Actor(self.obs_dim, self.act_dim, self.a_high, hidden_sizes).to(device)
        self.pi_optimizer = optim.Adam(self.pi.parameters(), lr=pi_lr)

        self.pi_target = TD3_Actor(self.obs_dim, self.act_dim, self.a_high, hidden_sizes).to(device)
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
        q1_values = self.q1(batch_obs, batch_act)
        q2_values = self.q2(batch_obs, batch_act)

        # Get target
        with torch.no_grad():
            # Noise for target action
            act_noise = torch.clamp(self.target_noise * torch.randn(batch_act.shape, device=device), -self.noise_clip, self.noise_clip)
            # Use pi target to get next action
            batch_act2_noisy = self.pi_target(batch_obs2) + act_noise
            # Clamp actions
            batch_act2 = torch.clamp(batch_act2_noisy, self.a_low, self.a_high)
            # Use the lesser of q targets to compute next-state values
            q_next_values = torch.minimum(self.q1_target(batch_obs2, batch_act2), self.q2_target(batch_obs2, batch_act2))

        target = batch_rew + self.gamma * (1 - batch_done) * q_next_values

        # Compute loss
        # Huber loss acts as MSE for small error
        # and MAE for large error - less sensitive to outlier
        criterion = nn.HuberLoss()
        loss1 = criterion(q1_values, target)
        loss2 = criterion(q2_values, target)

        return loss1, loss2


    def compute_pi_loss(self, batch_idx):
        batch_obs = torch.tensor(np.array(self.batch_obs)[batch_idx], dtype=torch.float32, device=self.device)
        policy_act = self.pi(batch_obs) # get action from policy

        q_values = self.q1(batch_obs, policy_act) # get q1 values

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
                    self.q1_optimizer.zero_grad()
                    self.q2_optimizer.zero_grad()
                    q1_loss, q2_loss = self.compute_q_loss(batch_idx)
                    q1_loss.backward()
                    q2_loss.backward()
                    # Clip gradient in-place
                    # torch.nn.utils.clip_grad_value_(self.q.parameters(), 100)
                    self.q1_optimizer.step()
                    self.q2_optimizer.step()


                    """Update policy and target networks"""
                    if self.updates % self.policy_delay == 0:
                        """Policy network learning"""
                        self.pi_optimizer.zero_grad()
                        # Freeze Q1 network - for its gradient not to be propagated
                        for p in self.q1.parameters():
                            p.requires_grad = False
                        # Compute pi loss
                        pi_loss = self.compute_pi_loss(batch_idx)
                        pi_loss.backward()
                        self.pi_optimizer.step()
                        # Unfreeze Q1 network
                        for p in self.q1.parameters():
                            p.requires_grad = True

                        
                        """Soft update of the target networks"""
                        # θ′ ← tau*θ + (1−tau)θ′
                        # Q target
                        target_q1_net_state_dict = self.q1_target.state_dict()
                        q1_net_state_dict = self.q1.state_dict()
                        for key in q1_net_state_dict:
                            target_q1_net_state_dict[key] = q1_net_state_dict[key]*self.tau + target_q1_net_state_dict[key]*(1-self.tau)
                        self.q1_target.load_state_dict(target_q1_net_state_dict)

                        target_q2_net_state_dict = self.q2_target.state_dict()
                        q2_net_state_dict = self.q2.state_dict()
                        for key in q2_net_state_dict:
                            target_q2_net_state_dict[key] = q2_net_state_dict[key]*self.tau + target_q2_net_state_dict[key]*(1-self.tau)
                        self.q2_target.load_state_dict(target_q2_net_state_dict)

                        # Policy target
                        target_pi_net_state_dict = self.pi_target.state_dict()
                        pi_net_state_dict = self.pi.state_dict()
                        for key in pi_net_state_dict:
                            target_pi_net_state_dict[key] = pi_net_state_dict[key]*self.tau + target_pi_net_state_dict[key]*(1-self.tau)
                        self.pi_target.load_state_dict(target_pi_net_state_dict)

                        avg_loss_pi += pi_loss.detach().item()

                    avg_loss_q += q1_loss.detach().item() + q2_loss.detach().item()
            
        # average loss over update steps
        avg_loss_q = avg_loss_q / updates if updates != 0 else 0.0
        avg_loss_pi = avg_loss_pi / (updates/self.policy_delay) if updates != 0 else 0.0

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

        torch.save(self.q1.state_dict(), dir + "critic1_" + name)
        torch.save(self.q2.state_dict(), dir + "critic2_" + name)
        torch.save(self.pi.state_dict(), dir + "actor_" + name)
        print(f'Model saved to {dir}')


    def load_model(self, dir, name):
        self.q1.load_state_dict(torch.load(dir + "critic1_" + name))
        self.q2.load_state_dict(torch.load(dir + "critic2_" + name))

        self.pi.load_state_dict(torch.load(dir + "actor_" + name))
        print(f'{name} model loaded from {dir}')
