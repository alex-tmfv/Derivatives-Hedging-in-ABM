import math
from typing import Optional, List

import torch
import torch.nn as nn
from torch.distributions import Normal

from .agents import Trader


def rolling_sigma_annual(
    prices: List[float],
    steps_per_year: int = 252,
    win: int = 30,
    eps: float = 1e-12,
):
    """
    Annualized realized vol from last `win` log-returns.
    Returns None until window is full.
    """
    if len(prices) < win + 1:
        return None
    logs = []
    for i in range(-win, 0):
        p0 = max(prices[i - 1], eps)
        p1 = max(prices[i], eps)
        logs.append(math.log(p1 / p0))
    if len(logs) < 2:
        return None
    m = sum(logs) / len(logs)
    var = sum((x - m) ** 2 for x in logs) / (len(logs) - 1)
    return max(1e-6, math.sqrt(var) * math.sqrt(steps_per_year))


class TinyPolicy(nn.Module):
    """
    Simple 2-layer MLP that outputs the *target* inventory (can be any real).
    We'll round to an integer and clip to limits inside the agent. Input dim can include optional L1/spread/dividend features.
    """
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RLHedger(Trader):
    """
    RL hedger: short N European calls at t_sell (via OptionsSell), then each tick
    sets a *target* stock inventory via a neural policy and trades to reach it.

    Optional state features: best bid/ask (L1) or bid–ask spread, and dividend yield.

    P&L:
      option_pnl = n_options * (premium - max(S_T - K, 0))
      hedge_pnl  = equity_T - equity_at_sell
      total_pnl  = option_pnl + hedge_pnl
    """
    def __init__(self,
                 market,
                 *,
                 expiry_it: int,
                 n_options: int = 1000,
                 premium: float = 0.0,
                 steps_per_year: int = 252,
                 sell_immediately: bool = False,
                 cash: float = 50_000,
                 state_len_rets: int = 10,
                 vol_window: int = 30,
                 sigma_initial_annual: float = 0.25,
                 policy: Optional[nn.Module] = None,
                 policy_path: Optional[str] = None,
                 device: str = "cpu",
                 inventory_clip: Optional[int] = None,
                 # training flags (REINFORCE)
                 training_mode: bool = False,
                 action_std: float = 5.0,
                 include_l1: bool = False,
                 include_spread: bool = False,
                 include_div_yield: bool = False):
        super().__init__(market, cash=cash, assets=0)
        self.type = "RLHedger"
        self.include_l1 = bool(include_l1)
        self.include_spread = bool(include_spread)
        self.include_div_yield = bool(include_div_yield)

        self.expiry_it = int(expiry_it)
        self.n_options = int(n_options)
        self.premium = float(premium)
        self.steps_per_year = int(steps_per_year)
        self.has_sold = False
        self.expiry_price: Optional[float] = None
        self.t_sell: Optional[int] = None
        self.strike: Optional[float] = None
        self.equity_at_sell: Optional[float] = None
        self.option_pnl: Optional[float] = None
        self.hedge_pnl_total: Optional[float] = None
        self.total_pnl: Optional[float] = None
        self.settle_price: Optional[float] = None

        self._tick = -1
        self._prices: List[float] = []
        self._rets: List[float] = []
        self._state_len_rets = int(state_len_rets)
        self._vol_window = int(vol_window)
        self._sigma_initial = float(sigma_initial_annual)

        self.device = device
        self.inventory_clip = inventory_clip
        extra = 0
        if self.include_l1:
            extra += 2          # best bid, best ask
        elif self.include_spread:
            extra += 1          # bid-ask spread only
        if self.include_div_yield:
            extra += 1          # dividend yield
        self.in_dim = 4 + self._state_len_rets + extra
        self.policy = policy if policy is not None else TinyPolicy(self.in_dim)
        if policy_path:
            self.policy.load_state_dict(torch.load(policy_path, map_location=device))
        self.policy.to(self.device)
        self.policy.eval()

        self.training_mode = bool(training_mode)
        self.action_std = float(action_std)
        self._logprobs: List[torch.Tensor] = []

        if sell_immediately:
            self.sell_option()

    def start_training(self, action_std: Optional[float] = None):
        """
        Enable stochastic actions and clear log-prob buffer.
        """
        self.training_mode = True
        if action_std is not None:
            self.action_std = float(action_std)
        self._logprobs = []
        self.policy.train()

    def stop_training(self):
        """
        Disable stochastic actions.
        """
        self.training_mode = False
        self.policy.eval()

    @property
    def sum_logprob(self) -> torch.Tensor:
        """
        Sum of per-step log-probabilities accumulated during the episode.
        Returns a scalar tensor on the correct device (0.0 if empty).
        """
        if not self._logprobs:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return torch.stack(self._logprobs).sum()

    def _get_l1(self):
        """Return (bid, ask) if available on the market, else (None, None)."""
        m = self.market
        # Try common attribute/method names
        for bname in ("best_bid", "bid", "get_best_bid", "get_bid"):
            bid = getattr(m, bname, None)
            bid = bid() if callable(bid) else bid
            if bid is not None:
                break
        else:
            bid = None
        for aname in ("best_ask", "ask", "get_best_ask", "get_ask"):
            ask = getattr(m, aname, None)
            ask = ask() if callable(ask) else ask
            if ask is not None:
                break
        else:
            ask = None
        return (float(bid), float(ask)) if (bid is not None and ask is not None) else (None, None)

    def _get_div_yield(self):
        """Return dividend yield q (annualized) if available, else 0.0."""
        m = self.market
        for name in ("div_yield", "dividend_yield", "q", "get_div_yield"):
            val = getattr(m, name, None)
            val = val() if callable(val) else val
            if isinstance(val, (int, float)):
                return float(val)
        return 0.0

    def call(self):
        self._tick += 1

        # update price history
        S = float(self.market.price())
        self._prices.append(S)
        if len(self._prices) >= 2:
            self._rets.append(math.log(self._prices[-1] / self._prices[-2]))

        # optional features
        bid = ask = None
        spread = None
        if self.include_l1 or self.include_spread:
            bid, ask = self._get_l1()
            if self.include_spread:
                if bid is not None and ask is not None:
                    spread = max(0.0, ask - bid)
                else:
                    tc = getattr(self.market, "tc", None)
                    if tc is None:
                        tc = getattr(self.market, "transaction_cost", None)
                        tc = tc() if callable(tc) else tc
                    spread = float(tc) if isinstance(tc, (int, float)) else 0.0
        div_yield = self._get_div_yield() if self.include_div_yield else None

        if self.has_sold and self._tick == self.expiry_it and self.expiry_price is None:
            self.expiry_price = float(self.market.price())

        if (not self.has_sold) or (self._tick >= self.expiry_it):
            return

        tau_steps = max(self.expiry_it - max(self._tick, self.t_sell or 0), 0)
        tau = tau_steps / float(self.steps_per_year)
        sigma = rolling_sigma_annual(self._prices, self.steps_per_year, self._vol_window) or self._sigma_initial
        tail = self._rets[-self._state_len_rets:]
        if len(tail) < self._state_len_rets:
            tail = [0.0] * (self._state_len_rets - len(tail)) + tail

        x = [S, tau, float(self.assets), float(sigma)]
        if self.include_l1 and (bid is not None and ask is not None):
            x += [float(bid), float(ask)]
        elif self.include_spread and (spread is not None):
            x += [float(spread)]
        if self.include_div_yield and (div_yield is not None):
            x += [float(div_yield)]
        x += tail
        xt = torch.tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)

        if self.training_mode:
            mean = self.policy(xt).squeeze(0)
            dist = Normal(mean, torch.tensor(self.action_std, dtype=torch.float32, device=self.device))
            a = dist.rsample()
            logp = dist.log_prob(a)
            self._logprobs.append(logp)
            target_float = a.item()
        else:
            with torch.no_grad():
                target_float = self.policy(xt).item()

        target = int(round(target_float))
        if self.inventory_clip is not None:
            target = max(-self.inventory_clip, min(self.inventory_clip, target))
        diff = target - int(self.assets)

        if diff > 0:
            self._buy_market(diff)
        elif diff < 0:
            self._sell_market(-diff)

    def sell_option(self, premium: Optional[float] = None, n_options: Optional[int] = None, current_it: Optional[int] = None):
        if self.has_sold:
            return
        S0 = float(self.market.price())
        self.strike = S0
        if premium is not None:
            self.premium = float(premium)
        if n_options is not None:
            self.n_options = int(n_options)
        self.has_sold = True
        self.t_sell = self._tick if current_it is None else int(current_it)
        self.equity_at_sell = self.equity()

    def settle_option(self):
        if not self.has_sold:
            self.option_pnl = 0.0
            self.hedge_pnl_total = 0.0
            self.total_pnl = 0.0
            self.settle_price = float(self.market.price())
            return
        if self.expiry_price is None:
            self.expiry_price = float(self.market.price())
        self.settle_price = float(self.expiry_price)
        payoff = max(self.settle_price - self.strike, 0.0)
        self.option_pnl = self.n_options * (self.premium - payoff)
        if self.equity_at_sell is None:
            self.equity_at_sell = self.equity()
        self.hedge_pnl_total = self.equity() - self.equity_at_sell
        self.total_pnl = self.option_pnl + self.hedge_pnl_total

    def save_policy(self, path: str):
        torch.save(self.policy.state_dict(), path)

    def load_policy(self, path: str):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        self.policy.eval()