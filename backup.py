# -*- coding: utf-8 -*-
import os
import torch
import torch.optim as optim
from tqdm import trange

from AgentBasedModel.environments.abm_env import HedgingEnv
from AgentBasedModel.agents.rl_hedger import TinyPolicy


def train(seed=123,
          epochs=200,
          batch_size=16,
          lr=1e-3,
          action_std=5.0,
          clip_grad=1.0,
          save_path="policies/rl_hedger.pt",
          device="cpu"):
    """
    REINFORCE with batch baseline.
    Reward = per-option TOTAL P&L (option + hedge).
    """
    torch.manual_seed(seed)

    env = HedgingEnv(N=500, t_sell=100, n_options=1000)
    policy = TinyPolicy(in_dim=14).to(device)  # [S, tau, assets, sigma] + 10 log-returns
    opt = optim.Adam(policy.parameters(), lr=lr)

    for ep in trange(epochs, desc="Train RLHedger"):
        opt.zero_grad()
        rewards = []
        logps = []

        # play a batch of independent episodes
        for b in range(batch_size):
            rl = env.run_episode(policy=policy,
                                 device=device,
                                 silent=True,
                                 base_seed=100000 * ep + b,
                                 training=True,
                                 action_std=action_std)
            # per-option terminal reward
            rewards.append(rl.total_pnl / rl.n_options)
            logps.append(rl.sum_logprob)  # tensor with grad

        R = torch.tensor(rewards, dtype=torch.float32, device=device)
        baseline = R.mean()
        loss_terms = []
        for i in range(batch_size):
            # REINFORCE: maximize E[R]  <=>  minimize -E[R]
            advantage = (R[i] - baseline).detach()
            loss_terms.append(-advantage * logps[i])
        loss = torch.stack(loss_terms).mean()

        loss.backward()
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), clip_grad)
        opt.step()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(policy.state_dict(), save_path)
    print(f"Saved -> {save_path}")


if __name__ == "__main__":
    train()