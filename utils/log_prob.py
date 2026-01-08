import numpy as np
import torch
import math

def gaussian_log_prob(mean, log_std, samples):
    std = torch.exp(log_std)
    logp = (torch.square(samples - mean) / torch.square(std) + 2*log_std + math.log(2*math.pi)).sum(axis=1) * -0.5
    return logp

def test_gaussian_log_prob(mean, log_std, samples):
    dist = torch.distributions.Normal(mean, torch.exp(log_std))
    logp = dist.log_prob(samples).sum(axis=-1)
    return logp

def main():
    batch_size = 32
    dim = 10

    x = torch.rand(batch_size, dim)
    mu = torch.rand(batch_size, dim)
    log_std = torch.rand(dim)

    your_gaussian_likelihood = gaussian_log_prob(x, mu, log_std)
    true_gaussian_likelihood = test_gaussian_log_prob(x, mu, log_std)

    your_result = your_gaussian_likelihood.detach().numpy()
    true_result = true_gaussian_likelihood.detach().numpy()

    correct = np.allclose(your_result, true_result)
    if correct:
        print("Correct")
        print(your_result)
        print(true_result)

if __name__ == "__main__":
    main()
