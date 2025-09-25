import os
import torch
import torch.optim as optim
from tqdm import trange

from AgentBasedModel.environments.abm_env import HedgingEnv
from AgentBasedModel.agents.rl_hedger import TinyPolicy

MODE = "cvar"
EPOCHS = 200
BATCH_SIZE = 16
LR = 1e-3
ACTION_STD = 5.0
CLIP_GRAD = 1.0
SAVE_PATH = "policies/rl_hedger5.pt"
DEVICE = "cpu"

LAMBDA = 0.2
ALPHA = 0.05

STATE_LEN_RETS = 10
INCLUDE_L1 = False
INCLUDE_SPREAD = True
INCLUDE_DIV_YIELD = True
DIV_YIELD = 0.0


def reinforce_loss_entropic(rewards, logps, lam: float, device: str):
    """
    rewards: list[float]  (per-option total P&L)
    logps:   list[tensor] (sum log-prob per episode; requires_grad=True)
    L = - E[ (U - baseline) * logpi ], where U = -exp(-λ R)
    """
    R = torch.tensor(rewards, dtype=torch.float32, device=device)
    U = -torch.exp(-lam * R)
    baseline = U.mean().detach()
    loss_terms = []
    for i in range(len(logps)):
        adv = (U[i] - baseline).detach()
        loss_terms.append(-adv * logps[i])
    return torch.stack(loss_terms).mean()


def reinforce_loss_cvar(rewards, logps, alpha: float, device: str):
    """
    Minimize CVaR_alpha of losses L = -R.
    Rockafellar–Uryasev surrogate with per-sample weights:

      q = quantile_alpha(L)  (stop-grad)
      w_i = relu(L_i - q) / (1 - alpha)   # tail weight (0 for non-tail)
      L = E[ w_i * logpi ]  (REINFORCE)

    Усиливаем градиент на хвостовых убытках, игнорируем центровые.
    """
    R = torch.tensor(rewards, dtype=torch.float32, device=device)
    L = -R
    q = torch.quantile(L.detach(), q=alpha)
    w = torch.relu(L - q) / max(1e-6, (1.0 - alpha))
    if w.sum() > 0:
        w = w / (w.sum() + 1e-8) * len(logps)

    loss_terms = []
    for i in range(len(logps)):
        loss_terms.append(w[i].detach() * logps[i])
    return torch.stack(loss_terms).mean()


def train(seed=123):
    torch.manual_seed(seed)

    env = HedgingEnv(
        N=500,
        t_sell=100,
        n_options=1000,
        include_l1=INCLUDE_L1,
        include_spread=INCLUDE_SPREAD,
        include_div_yield=INCLUDE_DIV_YIELD,
        div_yield=DIV_YIELD,
    )
    extra = 0
    if INCLUDE_L1:
        extra += 2          # best bid, best ask
    elif INCLUDE_SPREAD:
        extra += 1          # bid-ask spread only
    if INCLUDE_DIV_YIELD:
        extra += 1          # dividend yield
    in_dim = 4 + STATE_LEN_RETS + extra
    policy = TinyPolicy(in_dim=in_dim).to(DEVICE)
    opt = optim.Adam(policy.parameters(), lr=LR)

    pbar = trange(EPOCHS, desc=f"Train RLHedger ({MODE})")
    for ep in pbar:
        opt.zero_grad()
        rewards_total = []
        rewards_opt = []
        rewards_hedge = []
        logps = []

        for b in range(BATCH_SIZE):
            rl = env.run_episode(
                policy=policy,
                device=DEVICE,
                silent=True,
                base_seed=100000 * ep + b,
                training=True,
                action_std=ACTION_STD,
            )

            rewards_total.append(rl.total_pnl / rl.n_options)
            rewards_opt.append(rl.option_pnl / rl.n_options)
            rewards_hedge.append(rl.hedge_pnl_total)

            logps.append(rl.sum_logprob)

        if MODE == "entropic":
            loss = reinforce_loss_entropic(rewards_total, logps, lam=LAMBDA, device=DEVICE)
        elif MODE == "cvar":
            loss = reinforce_loss_cvar(rewards_total, logps, alpha=ALPHA, device=DEVICE)
        else:
            raise ValueError("MODE must be 'entropic' or 'cvar'")

        loss.backward()
        if CLIP_GRAD is not None:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), CLIP_GRAD)
        opt.step()

        Rt = torch.tensor(rewards_total, dtype=torch.float32)
        Ro = torch.tensor(rewards_opt, dtype=torch.float32)
        Rh = torch.tensor(rewards_hedge, dtype=torch.float32)

        mean_tot = Rt.mean().item()
        mean_opt = Ro.mean().item()
        mean_hdg = Rh.mean().item()
        q5 = torch.quantile(Rt, q=0.05).item()
        q95 = torch.quantile(Rt, q=0.95).item()

        pbar.set_postfix({
            "mean_tot": f"{mean_tot:.3f}",
            "mean_opt": f"{mean_opt:.3f}",
            "mean_hdg": f"{mean_hdg:.3f}",
            "q05": f"{q5:.3f}",
            "q95": f"{q95:.3f}",
        })

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    torch.save(policy.state_dict(), SAVE_PATH)
    print(f"Saved -> {SAVE_PATH}")


if __name__ == "__main__":
    train()