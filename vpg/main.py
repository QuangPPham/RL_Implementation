import gymnasium as gym
from RL_Implementations_Torch.vpg.core import VPG
import torch
import numpy as np

# if GPU is to be used
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

def train(policy, epochs, batch_size, train_v_iters, max_ep_len, render=False, dir=".", name="dummy.pth"):
    policy.train(epochs, batch_size, train_v_iters, max_ep_len, render)
    policy.save_model(dir, name)

def test(policy, env, max_ep_len, render, dir=".", name="dummy.pth"):
    policy.load_model(dir, name)

    obs,_ = env.reset()
    done = False
    ep_rews = []

    while not done:
        # act in the environment, convert obs to tensor first
        obs = np.array(obs).reshape((-1,))
        act = policy.actor.act(torch.as_tensor(obs, dtype=torch.float32, device=device)) # sample() doesn't compute grad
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
    dir = "/home/ppquang/Machine Learning/RL_Implementations_Torch/RL_Implementations_Torch/vpg/models/"
    env_name = "InvertedDoublePendulum-v5"
    filename = env_name + ".pth"

    train_env = gym.make(env_name)
    test_env = gym.make(env_name, render_mode="human")

    pi_lr = 5e-3
    v_lr = 1e-2
    vpg_train = VPG(env=train_env, actor_lr=pi_lr, critic_lr=v_lr, device=device)
    epochs = 100
    batch_size = 5000
    train_v_iters = 80
    max_ep_len = 500

    # for key, value in vpg_train.actor.state_dict().items():
    #     print(f"Key: {key}, Shape: {value.shape}")

    # train(vpg_train, epochs, batch_size, train_v_iters, max_ep_len, render=False, dir=dir, name=filename)

    vpg_test = VPG(env=test_env, device=device)
    # test(policy=vpg_test, env=test_env, max_ep_len=2*max_ep_len, render=True, dir=dir, name=filename)

if __name__ == "__main__":
    main()
