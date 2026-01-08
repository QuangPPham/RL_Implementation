def discounted_cum_sum(gamma, ep_rews):
    """
    Discounted cumulative sum
    """
    T = len(ep_rews)
    rtgs = [0]*T

    for i in reversed(range(T)):
        rtgs[i] = ep_rews[i] + (gamma*rtgs[i+1] if i+1 < T else 0.0)

    return rtgs

def dimensions(env):
    try:
        obs_dim = env.observation_space.shape[0]
    except:
        obs_dim = 1
    
    try:
        act_dim = env.action_space.shape[0]
        cont = True
    except:
        act_dim = env.action_space.n
        cont = False

    return obs_dim, act_dim, cont
