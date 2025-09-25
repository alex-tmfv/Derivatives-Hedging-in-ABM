# -*- coding: utf-8 -*-
from AgentBasedModel import *
from AgentBasedModel.events import OptionsSell
from AgentBasedModel.agents import NoHedger, DeltaHedger
from AgentBasedModel.agents.rl_hedger import RLHedger, TinyPolicy

import random
import numpy as np
import torch
import statistics as stats
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from tqdm import tqdm

# ----- knobs -----
N_RUNS = 100
N_TICKS = 500
T_SELL = 100
N_OPTIONS = 1000
PREMIUM = 0.0
RF = 5e-8
TC = 5e-8
VOL_WINDOW = 30
STEPS_PER_YEAR = 252
SIGMA_INIT = 0.25
MM_SOFTLIMIT = 100000
CROWD = 5
RL_POLICY_PATH = "AgentBasedModel/training/policies/rl_hedger5.pt"   # твой последний чекпоинт

# ----- logging knobs (safe defaults) -----
ENABLE_LOG = False                 # set True to write per-trade CSVs
LOG_AGENT = "DeltaHedger"          # or "RLHedger"
LOG_DIR = Path("logs")
LOG_SEED_OFFSET = 0
# always ensure the directory exists (harmless if not used)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Infer policy input dimension from checkpoint (first Linear layer width)
def _infer_policy_in_dim(ckpt_path: str) -> int:
    sd = torch.load(ckpt_path, map_location="cpu")
    w = sd.get("net.0.weight")
    if w is None:
        raise RuntimeError(f"Checkpoint {ckpt_path} lacks 'net.0.weight'")
    return int(w.shape[1])


# единый генератор "толпы"
def make_crowd(exchange, crowd=CROWD):
    return [
        *[Random(exchange, cash=100000, assets=0) for _ in range(crowd)],
        *[Fundamentalist(exchange, cash=100000, assets=0, access=3) for _ in range(crowd)],
        *[Chartist(exchange, cash=100000, assets=0) for _ in range(crowd)],
        *[Universalist(exchange, cash=100000, assets=0) for _ in range(crowd)],
    ]


def add_random_shock(events):
    # один ценовой шок в [200, 400] — как в обучении
    it = random.randint(200, 400)
    size = random.choice([-1, 1]) * random.uniform(5, 20)
    events.append(MarketPriceShock(it=it, price_change=size))


def save_trade_log(agent, path: Path):
    """
    Save per-trade log for DeltaHedger or RLHedger (if it exposes .trade_log).
    """
    rows = getattr(agent, "trade_log", None)
    if not rows:
        print(f"[log] no trade_log on agent {getattr(agent, 'type', type(agent).__name__)}")
        return
    # collect all keys present across records to produce a stable header
    header = []
    seen = set()
    for rec in rows:
        for k in rec.keys():
            if k not in seen:
                seen.add(k); header.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for rec in rows:
            w.writerow(rec)
    print(f"[log] saved {len(rows)} trades to {path}")


# ---- один прогон для NoHedger (не торгует) ----
def run_nohedger(seed):
    random.seed(seed)
    exchange = ExchangeAgent(price=100, std=20, volume=10000, rf=RF, transaction_cost=TC)
    nh = NoHedger(exchange, premium=PREMIUM, n_options=N_OPTIONS, sell_immediately=False, cash=1)
    traders = [nh, *make_crowd(exchange), MarketMaker(exchange, cash=1000000, assets=0, softlimit=MM_SOFTLIMIT)]
    events = [OptionsSell(it=T_SELL, sellers=[nh], premium=PREMIUM, n_options=N_OPTIONS)]
    add_random_shock(events)

    Simulator(exchange, traders, events).simulate(N_TICKS, silent=True)
    nh.settle_option()
    return nh.pnl / N_OPTIONS


# ---- один прогон для DeltaHedger ----
def run_deltahedger(seed):
    random.seed(seed)
    exchange = ExchangeAgent(price=100, std=20, volume=10000, rf=RF, transaction_cost=TC)
    dh = DeltaHedger(
        exchange,
        premium=PREMIUM,
        n_options=N_OPTIONS,
        expiry_it=N_TICKS - 1,
        vol_window=VOL_WINDOW,
        steps_per_year=STEPS_PER_YEAR,
        sigma_initial_annual=SIGMA_INIT,
        sell_immediately=False,
        cash=50000,
        rebalance_every=10,
    )
    traders = [dh, *make_crowd(exchange), MarketMaker(exchange, cash=1000000, assets=0, softlimit=MM_SOFTLIMIT)]
    events = [OptionsSell(it=T_SELL, sellers=[dh], premium=PREMIUM, n_options=N_OPTIONS)]
    add_random_shock(events)

    Simulator(exchange, traders, events).simulate(N_TICKS, silent=True)
    dh.settle_option()
    # optional: dump per-trade log for this single run (controlled outside)
    if ENABLE_LOG and LOG_AGENT == "DeltaHedger" and getattr(run_deltahedger, "_log_now", False):
        out_path = LOG_DIR / f"deltahedger_trades_seed{seed}.csv"
        save_trade_log(dh, out_path)
        # also dump step P&L curve
        steps_csv = LOG_DIR / f"deltahedger_hedge_steps_seed{seed}.csv"
        with steps_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tick", "step_pnl", "cum_pnl"])
            cum = 0.0
            for i, sp in enumerate(getattr(dh, "hedge_pnl_steps", []) or []):
                cum += float(sp)
                w.writerow([i, float(sp), float(cum)])
        print(f"[log] saved hedge step P&L to {steps_csv}")
    return dh.total_pnl / N_OPTIONS


# ---- один прогон для RLHedger (eval: без шума) ----
def run_rlhedger(seed):
    random.seed(seed)
    exchange = ExchangeAgent(price=100, std=20, volume=10000, rf=RF, transaction_cost=TC)
    # Build policy with input size that matches the checkpoint
    in_dim = _infer_policy_in_dim(RL_POLICY_PATH)
    policy = TinyPolicy(in_dim=in_dim)
    policy.load_state_dict(torch.load(RL_POLICY_PATH, map_location="cpu"))

    # Map extra features based on in_dim:
    # base dims = 4 ([S, tau, assets, sigma]) + 10 log-returns = 14
    # extra = in_dim - 14
    # We assume checkpoint with in_dim==16 was trained with: spread (1) + dividend_yield (1)
    extra = max(0, in_dim - 14)
    include_l1 = False
    include_spread = False
    include_div_yield = False
    if extra == 1:
        # assume spread only
        include_spread = True
    elif extra == 2:
        # prefer spread + dividend_yield over L1 (bid+ask) for this project
        include_spread = True
        include_div_yield = True
    elif extra >= 3:
        # fallback: if model is larger than expected, enable L1 and div as a superset
        include_l1 = True
        include_div_yield = True

    rl = RLHedger(
        exchange,
        expiry_it=N_TICKS - 1,
        n_options=N_OPTIONS,
        premium=PREMIUM,
        sell_immediately=False,
        cash=50000,
        policy=policy,
        device="cpu",
        inventory_clip=2000,
        include_l1=include_l1,
        include_spread=include_spread,
        include_div_yield=include_div_yield,
    )
    # по умолчанию training_mode False → детерминированный выход
    traders = [rl, *make_crowd(exchange), MarketMaker(exchange, cash=1000000, assets=0, softlimit=MM_SOFTLIMIT)]
    events = [OptionsSell(it=T_SELL, sellers=[rl], premium=PREMIUM, n_options=N_OPTIONS)]
    add_random_shock(events)

    Simulator(exchange, traders, events).simulate(N_TICKS, silent=True)
    rl.settle_option()
    if ENABLE_LOG and LOG_AGENT == "RLHedger" and getattr(run_rlhedger, "_log_now", False):
        out_path = LOG_DIR / f"rlhedger_trades_seed{seed}.csv"
        save_trade_log(rl, out_path)
    return rl.total_pnl / N_OPTIONS

# ---------- массовые прогоны (каждый агент в своей среде) ----------
BASE_SEED = 4242


def run_many(fn, n=N_RUNS, label=""):
    arr = []
    for i in tqdm(range(n), desc=f"{label} runs"):
        arr.append(fn(BASE_SEED + i))
    return np.array(arr, dtype=float)

pnl_nh = run_many(run_nohedger, label="NoHedger")
pnl_dh = run_many(run_deltahedger, label="DeltaHedger")
# NoHedger можно не считать второй раз поверх RL — он и так «не влияет».
pnl_rl = run_many(run_rlhedger, label="RLHedger")


# ---------- optional: single logged run ----------
if ENABLE_LOG:
    seed_to_log = BASE_SEED + int(LOG_SEED_OFFSET)
    if LOG_AGENT == "DeltaHedger":
        run_deltahedger._log_now = True
        _ = run_deltahedger(seed_to_log)
        run_deltahedger._log_now = False
    elif LOG_AGENT == "RLHedger":
        run_rlhedger._log_now = True
        _ = run_rlhedger(seed_to_log)
        run_rlhedger._log_now = False

# ---------- краткая сводка ----------
def summarize(name, arr):
    mean = float(np.mean(arr))
    stdev = float(np.std(arr))
    q5 = float(np.percentile(arr, 5))
    q95 = float(np.percentile(arr, 95))
    var5 = -q5
    print(f"{name}: mean={mean:.4f}  stdev={stdev:.4f}  q05={q5:.4f}  q95={q95:.4f}  VaR5={var5:.4f}")


print("\n=== Per-option P&L (separate worlds) ===")
summarize("NoHedger", pnl_nh)
summarize("DeltaHedger", pnl_dh)
summarize("RLHedger", pnl_rl)

# ---------- гистограммы ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(pnl_nh, bins=40); axes[0].set_title("NoHedger — per-option P&L")
axes[1].hist(pnl_dh, bins=40); axes[1].set_title("DeltaHedger — per-option TOTAL P&L")
axes[2].hist(pnl_rl, bins=40); axes[2].set_title("RLHedger — per-option TOTAL P&L")
for ax in axes:
    ax.set_xlabel("P&L per option"); ax.set_ylabel("Frequency")
plt.tight_layout(); plt.show()