from __future__ import annotations
import numpy as np


class MomentumPolicy:
    """
    Простая политика на импульсе + порог по спрэду.
    Действия: 0=hold, 1=buy 1, 2=sell 1.
    Хранит минимальное состояние (prev_mid).
    """
    def __init__(self, spread_threshold: float = 0.5):
        self.spread_threshold = float(spread_threshold)
        self.prev_mid = None

    def reset(self):
        self.prev_mid = None

    def choose_action(self, obs: np.ndarray, cash: float, assets: int) -> int:
        # obs = [mid, bid, ask, spread, last_div, t_frac]
        mid, bid, ask, spread, last_div, t_frac = obs
        action = 0
        tight = (np.isfinite(spread) and spread <= self.spread_threshold)
        if self.prev_mid is not None and tight:
            if np.isfinite(mid) and np.isfinite(ask) and (mid > self.prev_mid) and (cash >= ask):
                action = 1  # buy
            elif np.isfinite(mid) and (mid < self.prev_mid) and (assets > 0):
                action = 2  # sell
        self.prev_mid = mid
        return action