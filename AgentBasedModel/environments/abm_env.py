# -*- coding: utf-8 -*-
import random

from AgentBasedModel import *
from AgentBasedModel.events import OptionsSell
from AgentBasedModel.agents.rl_hedger import RLHedger, TinyPolicy


class HedgingEnv:
    """
    Thin episodic wrapper over your simulator.
    One call to run_episode(...) = one full simulation run.
    """
    def __init__(self, *,
                 N=500,
                 t_sell=100,
                 n_options=1000,
                 premium=0.0,
                 crowd=5,
                 rf=5e-8,
                 tc=5e-8,
                 mm_softlimit=100000,
                 div_yield: float = 0.0,
                 include_l1: bool = False,
                 include_spread: bool = False,
                 include_div_yield: bool = False):
        self.N = int(N)
        self.t_sell = int(t_sell)
        self.n_options = int(n_options)
        self.premium = float(premium)
        self.crowd = int(crowd)
        self.rf = rf
        self.tc = tc
        self.mm_softlimit = mm_softlimit
        self.div_yield = float(div_yield)
        self.include_l1 = bool(include_l1)
        self.include_spread = bool(include_spread)
        self.include_div_yield = bool(include_div_yield)

    def _make_crowd(self, exchange):
        return [
            *[Random(exchange, cash=100000, assets=0) for _ in range(self.crowd)],
            *[Fundamentalist(exchange, cash=100000, assets=0, access=3) for _ in range(self.crowd)],
            *[Chartist(exchange, cash=100000, assets=0) for _ in range(self.crowd)],
            *[Universalist(exchange, cash=100000, assets=0) for _ in range(self.crowd)],
        ]

    def run_episode(self,
                    policy=None,
                    device="cpu",
                    silent=True,
                    base_seed=None,
                    training=False,
                    action_std=5.0):
        """
        Returns the RLHedger after settlement; read rl.total_pnl / rl.n_options, etc.
        """
        if base_seed is not None:
            random.seed(base_seed)

        exchange = ExchangeAgent(price=100, std=20, volume=10000,
                                  rf=self.rf, transaction_cost=self.tc)
        exchange.tc = self.tc
        exchange.div_yield = self.div_yield

        rl = RLHedger(exchange,
                      expiry_it=self.N - 1,
                      n_options=self.n_options,
                      premium=self.premium,
                      sell_immediately=False,
                      cash=100000,
                      policy=policy,
                      device=device,
                      inventory_clip=2000,
                      include_l1=self.include_l1,
                      include_spread=self.include_spread,
                      include_div_yield=self.include_div_yield)

        if training:
            rl.start_training(action_std=action_std)

        traders = [
            rl,
            *self._make_crowd(exchange),
            MarketMaker(exchange, cash=1000000, assets=0, softlimit=self.mm_softlimit),
        ]
        events = [OptionsSell(it=self.t_sell, sellers=[rl], premium=self.premium, n_options=self.n_options)]

        # ---- random shock заранее, до старта ----
        shock_it = random.randint(200, 400)
        shock_size = random.choice([-1, 1]) * random.uniform(5, 20)
        events = [
            OptionsSell(it=self.t_sell, sellers=[rl], premium=self.premium, n_options=self.n_options),
            MarketPriceShock(it=shock_it, price_change=shock_size),
        ]

        # один прогон на N тиков
        Simulator(exchange, traders, events).simulate(self.N, silent=silent)

        # фиксируем результат
        rl.settle_option()

        return rl