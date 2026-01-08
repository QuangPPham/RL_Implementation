from RL_Implementations_Torch.utils.mlp import MLP
from RL_Implementations_Torch.utils.utils import dimensions, discounted_cum_sum

import torch
import torch.optim as optim
import torch.nn as nn
import torch.distributions as distributions
import numpy as np
import random
import os

# if GPU is to be used
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

class PPO_Critic(MLP):
    def __init__(self, input_dim, hidden_sizes=[64, 64], hidden_activation='tanh'):
        super().__init__(input_dim, 1, hidden_sizes, hidden_activation)

    def forward(self, obs):
        # Critical to ensure v has right shape. (batch, 1) -> (batch,)
        return torch.squeeze(self.net(obs), -1)


class PPO_Actor(MLP):
    def __init__(self, input_dim, output_dim, hidden_sizes=[64, 64], hidden_activation='tanh', Gaussian=False):
        super().__init__(input_dim, output_dim, hidden_sizes, hidden_activation)
        self.Gaussian = Gaussian
        if Gaussian:
            self.log_std = nn.Parameter(-0.5*torch.ones(self.output_dim)) # shape: (act,)

    def policy(self, obs):
        # Action space is continuous -> policy is diagonal Gaussian
        if self.Gaussian:
            mean = self.net(obs)
            std = torch.exp(self.log_std)
            dist = distributions.Normal(mean, std)

        # Action space is discrete -> policy is categorical
        else:
            logits = self.net(obs)
            dist = distributions.Categorical(logits=logits)
        
        return dist
    
    def act(self, obs, deterministic=False):
        with torch.no_grad():
            if deterministic:
                action = self.policy(obs).mean.cpu().numpy()
            else:
                # Sample action from policy
                action = self.policy(obs).sample().cpu().numpy()

        return action
    
    def log_prob(self, obs, act):
        # .log_prob(act) returns (batch, act) tensor consisting of log 
        # probabilities for each dimension so we need to sum it up
        if self.Gaussian:
            logp = self.policy(obs).log_prob(act).sum(axis=-1)

        # .log_prob(act) gives log probability for the specific action
        else:
            logp = self.policy(obs).log_prob(act)

        return logp


class PPO():
    def __init__(self, env, hidden_sizes = [64,64], hidden_activation = 'tanh',
                gamma=0.99, lamb=0.95, epsilon=0.2, actor_lr=3e-4, critic_lr=1e-3, device=device):
        """
        Class for running the Proximal Policy Optimization algorithm
        Inputs:
        - env: gym environment
        - hidden_sizes: hidden layer sizes in the MLP
        - hidden_activation: activation function for the hidden layers
        - batch_size: number of timesteps per epoch (NT = episodes * episode length)
        - gamma: discount factor
        - lambda: parameter for GAE
        """

        self.gamma = gamma
        self.lamb = lamb
        self.epsilon = epsilon
        self.env = env

        self.obs_dim, self.act_dim, self.cont = dimensions(env)

        # Actor
        self.actor = PPO_Actor(self.obs_dim, self.act_dim, hidden_sizes, hidden_activation, self.cont).to(device=device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        # Critic
        self.critic = PPO_Critic(self.obs_dim, hidden_sizes, hidden_activation).to(device=device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
    
    
    def compute_loss_actor(self, obs, act, adv, logpi_old):
        # Compute probability, with gradient
        logpi = self.actor.log_prob(obs, act)

        # Importance-sampling ratio: (batch,)
        ratio = torch.exp(logpi - logpi_old) # log(P_old/P_new) = log(P_old)-log(P_new)

        # Clip ratio, (batch,)
        clip = torch.clamp(ratio, 1.0-self.epsilon, 1.0+self.epsilon)

        # minus sign because we want to maximize
        loss = -torch.minimum(ratio*adv, clip*adv).mean()

        return loss
    
    
    def compute_loss_critic(self, obs, rtgs):
        # Compute difference between value function and reward to go
        value_error = self.critic(obs) - rtgs

        # Batch mean squared loss
        return (value_error**2).mean()
    

    def compute_advantage(self, obs, rews, terminated):
        """
        Compute generalized advantage estimator
        """
        # get values as numpy array
        with torch.no_grad():
            values = self.critic(obs).cpu().numpy()

        if terminated:
            # if environmental termination, then do not bootstrap last value
            next_values = np.append(values[1:], 0.0)
        else:
            # if time limit truncation, bootstrap last value
            # next_last_obs already appended to obs
            next_values = values[1:].copy()
            values = values[:-1].copy()

        # delta = r + gamma*V[s'] - V[s]
        deltas = (rews + self.gamma * next_values - values)
        adv = discounted_cum_sum(self.gamma*self.lamb, deltas)

        return adv


    def train_one_epoch(self, batch_size, train_v_iters, train_pi_iters, max_ep_len, render):
        # For computing loss
        batch_obs, batch_acts, batch_rews = [], [], []
        # For critic loss
        batch_rtgs = []
        # For actor loss
        batch_adv = []
        batch_logp = []

        # For statistics
        batch_rets, batch_lens = [], []

        # Reset environment
        obs, _ = self.env.reset()
        done = False
        ep_rews = []
        ep_obs = []

        # Collect experience
        while True:

            # render first epsisode only
            if len(batch_rets)==0 and render:
                self.env.render()

            # save obs
            try:
                batch_obs.append(obs.copy())
                ep_obs.append(obs.copy())
            except:
                # when obs is an integer -> reshape to 1D array
                obs = np.array(obs).reshape((1,))
                batch_obs.append(obs.copy())
                ep_obs.append(obs.copy())

            # get action, convert obs to tensor first
            act = self.actor.act(torch.as_tensor(obs, dtype=torch.float32, device=device))

            # get old policy for PPO
            with torch.no_grad():
                logp = self.actor.log_prob(torch.as_tensor(obs, dtype=torch.float32, device=device), torch.as_tensor(act, dtype=torch.float32, device=device))
                batch_logp.append(logp.cpu().numpy())
            
            # Act in the environment
            obs, rew, terminated, truncated, _ = self.env.step(act)
            truncated = truncated or len(ep_rews) == max_ep_len-1

            done = terminated or truncated

            # save acts, rews
            batch_acts.append(act)
            ep_rews.append(rew)

            # Handle time limits
            if truncated:
                try:
                    ep_obs.append(obs.copy())
                except:
                    # when obs is an integer -> reshape to 1D array
                    obs = np.array(obs).reshape((1,))
                    ep_obs.append(obs.copy())

            # If episode is over, record info
            if done:
                # Record statistics
                ep_ret, ep_len = sum(ep_rews), len(ep_rews)
                batch_rets.append(ep_ret)
                batch_lens.append(ep_len)
                batch_rews += ep_rews

                # Compute reward-to-go for this episode
                rtgs = discounted_cum_sum(self.gamma, ep_rews)
                batch_rtgs += rtgs

                # Compute GAE advantages for this episode (use per-episode obs/rews)
                batch_adv += self.compute_advantage(obs = torch.as_tensor(np.array(ep_obs), dtype=torch.float32, device=device),
                                                    rews = np.array(ep_rews, dtype=np.float32), terminated=terminated)

                # Reset environment
                obs, _ = self.env.reset()
                done = False
                ep_rews = []
                ep_obs = []

                # Finish gathering data once batch_size is reached
                if len(batch_obs) > batch_size:
                    break

        # Advantage normalization
        batch_adv = np.array(batch_adv, dtype=np.float32)
        batch_adv = (batch_adv - batch_adv.mean()) / (batch_adv.std() + 1e-8)

        # Train policy
        cum_loss_pi = 0.0
        for i in range(train_pi_iters):
            self.actor_optimizer.zero_grad()

            if self.cont:
                loss_pi = self.compute_loss_actor(obs = torch.as_tensor(np.array(batch_obs),  dtype=torch.float32, device=device),
                                                  act = torch.as_tensor(np.array(batch_acts), dtype=torch.float32, device=device),
                                                  adv = torch.as_tensor(batch_adv, dtype=torch.float32, device=device),
                                            logpi_old = torch.as_tensor(np.array(batch_logp), dtype=torch.float32, device=device))
            # int for discrete actions
            else:
                loss_pi = self.compute_loss_actor(obs = torch.as_tensor(np.array(batch_obs),  dtype=torch.float32, device=device),
                                                  act = torch.as_tensor(np.array(batch_acts), dtype=torch.int64, device=device),
                                                  adv = torch.as_tensor(batch_adv, dtype=torch.float32, device=device),
                                            logpi_old = torch.as_tensor(np.array(batch_logp), dtype=torch.float32, device=device))
            
            loss_pi.backward()
            self.actor_optimizer.step()
            cum_loss_pi += loss_pi
        
        cum_loss_pi /= train_pi_iters

        # Train value function
        cum_loss_v = 0.0
        for i in range(train_v_iters):
            self.critic_optimizer.zero_grad()
            loss_v = self.compute_loss_critic(obs = torch.as_tensor(np.array(batch_obs),  dtype=torch.float32, device=device),
                                              rtgs= torch.as_tensor(np.array(batch_rtgs), dtype=torch.float32, device=device))
            loss_v.backward()
            self.critic_optimizer.step()
            cum_loss_v += loss_v
            
        cum_loss_v /= train_v_iters

        return cum_loss_pi, cum_loss_v, batch_rets, batch_lens


    def train(self, epoch=50, batch_size=5000, train_v_iters=80, train_pi_iters=90, max_ep_len=1000, render=False):
        for i in range(epoch):
            loss_pi, loss_v, batch_rets, batch_lens = self.train_one_epoch(batch_size, train_v_iters, train_pi_iters, max_ep_len, render)
            print('epoch: %3d \t actor loss: %.3f \t critic loss: %.3f \t return: %.3f \t ep_len: %.3f'%
                    (i, loss_pi, loss_v, np.mean(batch_rets), np.mean(batch_lens)))

        print("Training done!")
        self.env.close()

    def save_model(self, dir, name):
        # Ensure the target directory exists (create if it doesn't)
        os.makedirs(dir, exist_ok=True)

        torch.save(self.actor.state_dict(), dir + "actor_" + name)
        torch.save(self.critic.state_dict(), dir + "critic_" + name)
        print(f'Model saved to {dir}')

    def load_model(self, dir, name):
        self.actor.load_state_dict(torch.load(dir + "actor_" + name))
        self.critic.load_state_dict(torch.load(dir + "critic_" + name))
        print(f'{name} model loaded from {dir}')
