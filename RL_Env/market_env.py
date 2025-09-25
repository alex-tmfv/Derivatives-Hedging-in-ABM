from __future__ import annotations
import random
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from AgentBasedModel.agents.agents import (ExchangeAgent, Trader, Random, Fundamentalist, Chartist, Universalist, MarketMaker)
from AgentBasedModel.simulator.simulator import Simulator
from AgentBasedModel.events.events import MarketPriceShock, FundamentalPriceShock

# --- RL-controlled trader (placeholder) ---
class RLTrader(Trader):
    """Externally controlled trader. We'll train policies later.
    For now: call() is a no-op so Simulator can iterate; act_* helpers do market orders of 1 lot.
    """
    def __init__(self, market: ExchangeAgent, cash: float, assets: int = 0, name: str = "RL"):
        super().__init__(market, cash, assets)
        self.type = name  # shows up in info.types if used

    def call(self):
        # Simulator expects every trader to have call(); RL actions come from env.step()
        return None

    # minimal action helpers — can be replaced by learned policy later
    def act_buy_market(self, qty: int = 1) -> int:
        return self._buy_market(int(qty))

    def act_sell_market(self, qty: int = 1) -> int:
        return self._sell_market(int(qty))



@dataclass
class ShockConfig:
    prob: float = 0.10
    deltas: Tuple[int, ...] = (-10, -5, 5, 10)
    types: Tuple[str, ...] = ("MarketPriceShock", "FundamentalPriceShock")

    def maybe_sample(self, T: int, rng: random.Random):
        if rng.random() >= self.prob:
            return []
        it = rng.randint(max(1, T // 6), max(2, (5 * T) // 6))
        dp = rng.choice(self.deltas)
        typ = rng.choice(self.types)
        if typ == "MarketPriceShock":
            return [MarketPriceShock(it, dp)]
        return [FundamentalPriceShock(it, dp)]

# --- centralized executed-trade logging (exchange wrapper) ---
from dataclasses import dataclass

@dataclass
class Trade:
    tick: int
    side: str      # taker side: 'BUY' or 'SELL'
    qty: int
    price: float
    taker_id: int
    taker_type: str

class TradeRecorder:
    def __init__(self):
        self.current_tick: int = 0
        self.trades: List[Trade] = []
    def set_tick(self, t: int):
        self.current_tick = int(t)
    def log(self, side: str, qty: int, price: float, taker):
        if qty <= 0:
            return
        self.trades.append(Trade(
            tick=self.current_tick,
            side=side,
            qty=int(qty),
            price=float(price),
            taker_id=getattr(taker, 'id', -1),
            taker_type=getattr(taker, 'type', 'Unknown'),
        ))

class LoggingExchange(ExchangeAgent):
    def __init__(self, *args, recorder: TradeRecorder = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._recorder = recorder
    def limit_order(self, order):
        if self._recorder is None:
            return super().limit_order(order)
        before = int(getattr(order, 'qty', 0))
        side = 'BUY' if getattr(order, 'order_type', '') == 'bid' else 'SELL'
        super().limit_order(order)
        after = int(getattr(order, 'qty', 0))
        executed = max(0, before - after)
        if executed > 0:
            sp = self.spread() or {}
            px = float(sp.get('ask' if side == 'BUY' else 'bid', self.price()))
            taker = getattr(order, 'owner', None) or getattr(order, 'trader', None) or getattr(order, 'agent', None)
            self._recorder.log(side=side, qty=executed, price=px, taker=taker)
    def market_order(self, order):
        if self._recorder is None:
            return super().market_order(order)
        before = int(getattr(order, 'qty', 0))
        side = 'BUY' if getattr(order, 'order_type', '') == 'bid' else 'SELL'
        res = super().market_order(order)
        after = int(getattr(res, 'qty', 0))
        executed = max(0, before - after)
        sp = self.spread() or {}
        px = float(sp.get('ask' if side == 'BUY' else 'bid', self.price())) if sp else float(self.price())
        if executed > 0:
            taker = getattr(order, 'owner', None) or getattr(order, 'trader', None) or getattr(order, 'agent', None)
            self._recorder.log(side=side, qty=executed, price=px, taker=taker)
        return res


class MarketEnv:
    """
    Passive single-simulation wrapper around AgentBasedModel.

    - reset(): creates a fresh Exchange + background traders (+ optional single shock)
    - step(): advances Simulator by 1 tick. No external actions are applied.

    Observation (np.ndarray[float]):
        [mid, bid, ask, spread, last_div, t_frac]
    Reward:
        0.0 (no-control environment)
    Done:
        True when ticks have reached the configured horizon.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        ticks: int = 300,
        n_per_type: int = 10,
        has_mm: int = 1,
        rl_cash: float = 1000,
        rl_assets: int = 0,
        exchange_kwargs: Optional[dict] = None,  # e.g. dict(volume=1000, rf=0.005, transaction_cost=0.01)
        shock: Optional[ShockConfig] = ShockConfig(),
    ):
        self.rng = random.Random(seed)
        np.random.seed(seed)

        self.T = int(ticks)
        self.n_per_type = int(n_per_type)
        self.has_mm = int(has_mm)
        self.exchange_kwargs = dict(exchange_kwargs or {})
        self.shock_cfg = shock

        self.rl_init_cash = float(rl_cash)
        self.rl_init_assets = int(rl_assets)

        # runtime state
        self.exchange: Optional[ExchangeAgent] = None
        self.traders: List[Trader] = []
        self.rl: Optional[RLTrader] = None
        self._last_portfolio: Optional[float] = None
        self.sim: Optional[Simulator] = None
        self.t: int = 0
        self.trade_recorder: TradeRecorder = TradeRecorder()

    # --- helpers ---
    def _build_exchange(self) -> ExchangeAgent:
        return LoggingExchange(**self.exchange_kwargs, recorder=self.trade_recorder)

    def _build_traders(self, exchange: ExchangeAgent) -> List[Trader]:
        self.rl = RLTrader(exchange, cash=self.rl_init_cash, assets=self.rl_init_assets)
        others = [
            *[Random(exchange, 10 ** 3) for _ in range(self.n_per_type)],
            *[Fundamentalist(exchange, 10 ** 3) for _ in range(self.n_per_type)],
            *[Chartist(exchange, 10 ** 3) for _ in range(self.n_per_type)],
            *[Universalist(exchange, 10 ** 3) for _ in range(self.n_per_type)],
            *[MarketMaker(exchange, 10 ** 4) for _ in range(self.has_mm)],
        ]
        return [self.rl, *others]

    def _spread_top(self):
        sp = self.exchange.spread()
        if not sp:
            return np.nan, np.nan, np.nan
        bid, ask = sp.get('bid', np.nan), sp.get('ask', np.nan)
        mid = (bid + ask) / 2.0 if np.isfinite(bid) and np.isfinite(ask) else np.nan
        return bid, ask, mid

    def _obs(self) -> np.ndarray:
        bid, ask, mid = self._spread_top()
        spread = (ask - bid) if (np.isfinite(bid) and np.isfinite(ask)) else np.nan
        last_div = self.sim.info.dividends[-1] if (self.sim and self.sim.info.dividends) else 0.0
        t_frac = self.t / self.T
        return np.array([mid, bid, ask, spread, last_div, t_frac], dtype=float)

    def _rl_portfolio_value(self) -> float:
        price = self.exchange.price()
        p = float(price) if price is not None else 0.0
        cash = self.rl.cash if self.rl else 0.0
        assets = self.rl.assets if self.rl else 0
        return cash + assets * p

    # --- public API ---
    def reset(self) -> np.ndarray:
        self.t = 0
        self.exchange = self._build_exchange()
        self.traders = self._build_traders(self.exchange)
        events = self.shock_cfg.maybe_sample(self.T, self.rng) if self.shock_cfg else []
        self.sim = Simulator(exchange=self.exchange, traders=self.traders, events=events)
        self._last_portfolio = self._rl_portfolio_value()
        return self._obs()

    def step(self, action: Optional[int] = None) -> Tuple[np.ndarray, float, bool, dict]:
        if self.sim is None or self.exchange is None:
            raise RuntimeError("Call reset() before step().")
        self.trade_recorder.set_tick(self.t)
        # Apply RL action before advancing the simulator (placeholder policy)
        if action is not None and self.rl is not None:
            if action == 1:
                self.rl.act_buy_market(1)
            elif action == 2:
                self.rl.act_sell_market(1)
            # else: 0 or any other -> hold
        self.sim.simulate(1, silent=True)
        self.t += 1
        # Reward: change in RL portfolio value (P&L)
        pnl_now = self._rl_portfolio_value()
        raw_reward = pnl_now - (self._last_portfolio if self._last_portfolio is not None else pnl_now)
        reward = float(raw_reward)
        self._last_portfolio = pnl_now
        obs = self._obs()
        done = self.t >= self.T
        info = {
            't': self.t,
            'price': float(self.exchange.price() or 0.0),
            'rl_cash': float(self.rl.cash if self.rl else 0.0),
            'rl_assets': int(self.rl.assets if self.rl else 0),
            'rl_portfolio': float(pnl_now),
        }
        return obs, reward, bool(done), info

    def realized_volume_by_type(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for tr in self.trade_recorder.trades:
            out[tr.taker_type] = out.get(tr.taker_type, 0) + tr.qty
        return out

    def realized_volume_by_tick(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for tr in self.trade_recorder.trades:
            out[tr.tick] = out.get(tr.tick, 0) + tr.qty
        return out

    @property
    def observation_size(self) -> int:
        return 6