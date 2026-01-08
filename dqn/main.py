import gymnasium as gym
from RL_Implementations_Torch.dqn.core import DQN
import torch
import numpy as np

# if GPU is to be used
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)


def train(policy, epochs, steps_per_epoch, max_ep_len, render=False, dir=".", name="dummy.pth"):
    policy.train(epochs, steps_per_epoch, max_ep_len, render)
    policy.save_model(dir, name)


def test(policy, env, max_ep_len, render, dir=".", name="dummy.pth"):
    policy.load_model(dir, name)

    obs,_ = env.reset()
    done = False
    ep_rews = []

    while not done:
        # act in the environment, convert obs to tensor first
        obs = np.array(obs).reshape((-1,))
        act = policy.select_action(torch.tensor(obs, dtype=torch.float32, device=device))
        obs, rew, terminated, truncated, _ = env.step(act)
        done = terminated or len(ep_rews) == max_ep_len-1

        if render:
            env.render()

        # save rewards
        ep_rews.append(rew)
    
    # Collect statistics when done
    ep_ret, ep_len = sum(ep_rews), len(ep_rews)
    env.close()

    print('ave_rew: %.3f \t return: %.3f \t ep_len: %.3f'%
            (np.mean(ep_rews), ep_ret, ep_len))   

    return ep_ret, ep_len

def main():
    dir = "/home/ppquang/Machine Learning/RL_Implementations_Torch/RL_Implementations_Torch/dqn/models/"
    env_name = "MountainCar-v0"
    filename = env_name + ".pth"

    train_env = gym.make(env_name)
    test_env = gym.make(env_name, render_mode="human")

    epochs = 40
    steps_per_epoch = 5000
    max_ep_len = 300

    lr = 1e-3
    eps_start = 0.95
    eps_end = 0.05
    eps_decay = epochs*steps_per_epoch/10
    target_update_freq = 100
    update_after = 1000
    update_every = 4
    gradient_steps = 1
    batch_size = 100
    
    dqn_train = DQN(env=train_env, lr=lr, eps_end=eps_end, eps_start=eps_start, eps_decay=eps_decay,
                    update_after=update_after, update_every=update_every, gradient_steps=gradient_steps,
                    target_update_freq=target_update_freq, batch_size=batch_size, 
                    device=device)
    # train(dqn_train, epochs, steps_per_epoch, max_ep_len, render=False, dir=dir, name=filename)

    dqn_test = DQN(env=test_env, eps_start=0.0, device=device)

    # test(policy=dqn_test, env=test_env, max_ep_len=2*max_ep_len, render=True, dir=dir, name=filename)

if __name__ == "__main__":
    main()
