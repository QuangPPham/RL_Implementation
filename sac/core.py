from RL_Implementations_Torch.utils.mlp import MLP
from RL_Implementations_Torch.utils.utils import dimensions

import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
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

LOG_STD_MAX = 2
LOG_STD_MIN = -20

"""
TO-DO:
Handle truncation
"""


class SAC_Actor(MLP):
    def __init__(self, obs_dim, act_dim, a_high=None, hidden_sizes=[64, 64], hidden_activation='tanh', Gaussian=False):
        super().__init__(input_dim=obs_dim, output_dim=hidden_sizes[-1], hidden_sizes=hidden_sizes[:-1],
                         hidden_activation=hidden_activation, output_activation=hidden_activation)
        self.Gaussian = Gaussian
        if Gaussian:
            # Share deep layers for mean and std network
            self.mu_layer = nn.Linear(hidden_sizes[-1], act_dim)
            self.log_std_layer = nn.Linear(hidden_sizes[-1], act_dim)
            # action limit
            self.a_high = a_high
        else:
            self.out_layer = nn.Linear(hidden_sizes[-1], act_dim)
    
    def policy(self, obs):
        # Action space is continuous -> policy is diagonal Gaussian
        if self.Gaussian:
            net_out = self.net(obs)
            mean = self.mu_layer(net_out)
            log_std = torch.clamp(self.log_std_layer(net_out), LOG_STD_MIN, LOG_STD_MAX)
            std = torch.exp(log_std)
            dist = distributions.Normal(mean, std)

        # Action space is discrete -> policy is categorical
        else:
            logits = self.out_layer(self.net(obs))
            dist = distributions.Categorical(logits=logits)
        
        return dist
    
    def act(self, obs, deterministic=False):
        # Sample action from policy
        if deterministic:
            act = self.policy(obs).mean
        else:
            # .rsample() uses reparameterization trick to let gradient pass through
            act = self.policy(obs).rsample()

        """
        Log-prob: requires pre-squashed action
        """
        if self.Gaussian:
            logp = self.policy(obs).log_prob(act).sum(axis=-1)
            # SAC-specific log_prop
            logp -= (2*(np.log(2) - act - F.softplus(-2*act))).sum(axis=-1)
        # .log_prob(act) gives log probability for the specific action
        else:
            logp = self.policy(obs).log_prob(act)

        """
        Squashing action
        """
        if self.Gaussian:
            act = self.a_high * torch.tanh(act)

        return act, logp
    

class SAC():
    def __init__(self, env, hidden_sizes = [64, 64], pi_lr=3e-4, q_lr=1e-3, gamma=0.99, tau=0.005,
                 alpha=0.2, replay_size=30000, start_steps=1000, update_after=1000, update_every=1,
                 gradient_steps=-1, policy_delay=0, batch_size=100, device=device):
        """
        TD3 class
        Inputs:
        - tau: polyak parameter for target net weights update (1.0 = hard update)
        - alpha: trade-off coefficient between action entropy and expected reward
        - replay_size: maximum size of replay buffer
        - start_steps: number of steps for running random action selection before real policy, helps with exploration
        - update_after: minimum number of experience before starting to update gradient
        - update_every: number of env steps before model update
        - gradient_steps: number of gradient updates for every model update (-1 means update for however long "update_every" is)
        - policy_delay: number of main Q networks update before updating the policy and target networks (default: 0 (update every step))
        - batch_size: batch size of env updates for updating the Q-Network
        """
        self.env = env
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.device = device

        self.start_steps = start_steps
        self.update_after = update_after
        self.update_every = update_every
        if gradient_steps == -1:
            self.gradient_steps = self.update_every
        else:
            self.gradient_steps = gradient_steps     

        self.batch_size = batch_size

        if policy_delay == 0:
            self.policy_delay = 1
        else:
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

        # Policy network
        self.pi = SAC_Actor(self.obs_dim, self.act_dim, self.a_high, hidden_sizes, Gaussian=cont).to(device)
        self.pi_optimizer = optim.Adam(self.pi.parameters(), lr=pi_lr)

        # Replay buffer
        self.batch_obs = deque(maxlen=replay_size)
        self.batch_act = deque(maxlen=replay_size)
        self.batch_rew = deque(maxlen=replay_size)
        self.batch_done= deque(maxlen=replay_size)
        self.batch_obs2= deque(maxlen=replay_size)

        # Total steps counter, for epsilon decay, and updating frequency
        self.t = 0
        self.updates = 0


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
            # Use policy to sample next action
            batch_act2, log_prop = self.pi.act(batch_obs2)
            # Use the lesser of q targets to compute next-state values, and get log_probs
            q_next_values = torch.minimum(self.q1_target(batch_obs2, batch_act2), self.q2_target(batch_obs2, batch_act2))

        target = batch_rew + self.gamma * (1 - batch_done) * (q_next_values - self.alpha*log_prop)

        # Compute loss
        # Huber loss acts as MSE for small error
        # and MAE for large error - less sensitive to outlier
        criterion = nn.HuberLoss()
        loss1 = criterion(q1_values, target)
        loss2 = criterion(q2_values, target)

        return loss1, loss2


    def compute_pi_loss(self, batch_idx):
        batch_obs = torch.tensor(np.array(self.batch_obs)[batch_idx], dtype=torch.float32, device=self.device)
        policy_act, log_prob = self.pi.act(batch_obs) # get action from policy, use reparameterization trick

        # Don't use with_torch.no_grad() here since the parameter of policy network still goes here
        q_values = torch.minimum(self.q1(batch_obs, policy_act), self.q2(batch_obs, policy_act)) # get min q values

        loss = -(q_values - self.alpha*log_prob).mean() # negative for gradient ascent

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
                with torch.no_grad():
                    act, _ = self.pi.act(torch.tensor(obs, dtype=torch.float32, device=device))
                    act = act.cpu().numpy()
            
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
                        # Freeze Q networks - for their gradients not to be propagated
                        for p in self.q1.parameters():
                            p.requires_grad = False
                        for p in self.q2.parameters():
                            p.requires_grad = False
                        # Compute pi loss
                        pi_loss = self.compute_pi_loss(batch_idx)
                        pi_loss.backward()
                        self.pi_optimizer.step()
                        # Unfreeze Q networks
                        for p in self.q1.parameters():
                            p.requires_grad = True
                        for p in self.q2.parameters():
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
