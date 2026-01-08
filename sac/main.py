import gymnasium as gym
from RL_Implementations_Torch.sac.core import SAC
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

        with torch.no_grad():
            act, _ = policy.pi.act(torch.tensor(obs, dtype=torch.float32, device=device), deterministic=True)
            act = act.cpu().numpy()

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
    dir = "/home/ppquang/Machine Learning/RL_Implementations_Torch/RL_Implementations_Torch/sac/models/"
    env_name = "InvertedDoublePendulum-v5"
    filename = env_name + ".pth"

    train_env = gym.make(env_name)
    test_env = gym.make(env_name, render_mode="human")

    epochs = 10
    steps_per_epoch = 5000
    max_ep_len = 500

    pi_lr = 1e-3
    q_lr = 1e-3

    start_steps = 1000
    update_after = 1000
    update_every = 1
    gradient_steps = 1
    batch_size = 100

    sac_train = SAC(env=train_env, pi_lr=pi_lr, q_lr=q_lr, start_steps=start_steps, update_after=update_after,
                     update_every=update_every, gradient_steps=gradient_steps, batch_size=batch_size, device=device)

    # train(sac_train, epochs, steps_per_epoch, max_ep_len, render=False, dir=dir, name=filename)

    sac_test = SAC(env=test_env, device=device)

    test(policy=sac_test, env=test_env, max_ep_len=4*max_ep_len, render=True, dir=dir, name=filename)

if __name__ == "__main__":
    main()
