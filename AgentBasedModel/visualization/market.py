from AgentBasedModel.simulator import SimulatorInfo
import AgentBasedModel.utils.math as math
import matplotlib.pyplot as plt
import numpy as np


def plot_price(info: SimulatorInfo, spread=False, rolling: int = 1, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.title('Stock Price') if rolling == 1 else plt.title(f'Stock Price (MA {rolling})')
    plt.xlabel('Iterations')
    plt.ylabel('Price')
    plt.plot(range(rolling - 1, len(info.prices)), math.rolling(info.prices, rolling), color='black')
    if spread:
        v1 = [el['bid'] for el in info.spreads]
        v2 = [el['ask'] for el in info.spreads]
        plt.plot(range(rolling - 1, len(v1)), math.rolling(v1, rolling), label='bid', color='green')
        plt.plot(range(rolling - 1, len(v2)), math.rolling(v2, rolling), label='ask', color='red')
    plt.show()


def plot_price_fundamental(info: SimulatorInfo, spread=False, access: int = 1, rolling: int = 1, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    if rolling == 1:
        plt.title('Stock Fundamental and Market value')
    else:
        plt.title(f'Stock Fundamental and Market value (MA {rolling})')
    plt.xlabel('Iterations')
    plt.ylabel('Present value')
    if spread:
        v1 = [el['bid'] for el in info.spreads]
        v2 = [el['ask'] for el in info.spreads]
        plt.plot(range(rolling - 1, len(v1)), math.rolling(v1, rolling), label='bid', color='green')
        plt.plot(range(rolling - 1, len(v2)), math.rolling(v2, rolling), label='ask', color='red')
    plt.plot(range(rolling - 1, len(info.prices)), math.rolling(info.prices, rolling), label='market value', color='black')
    plt.plot(range(rolling - 1, len(info.prices)), math.rolling(info.fundamental_value(access), rolling),
             label='fundamental value')
    plt.legend()
    plt.show()


def plot_arbitrage(info: SimulatorInfo, access: int = 1, rolling: int = 1, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    if rolling == 1:
        plt.title('Stock Fundamental and Market value difference %')
    else:
        plt.title(f'Stock Fundamental and Market value difference % (MA {rolling})')
    plt.xlabel('Iterations')
    plt.ylabel('Present value')
    market = info.prices
    fundamental = info.fundamental_value(access)
    arbitrage = [(fundamental[i] - market[i]) / fundamental[i] for i in range(len(market))]
    plt.plot(range(rolling, len(arbitrage)), math.rolling(arbitrage, rolling), color='black')
    plt.show()


def plot_dividend(info: SimulatorInfo, rolling: int = 1, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.title('Stock Dividend') if rolling == 1 else plt.title(f'Stock Dividend (MA {rolling})')
    plt.xlabel('Iterations')
    plt.ylabel('Dividend')
    plt.plot(range(rolling, len(info.dividends)), math.rolling(info.dividends, rolling), color='black')
    plt.show()


def plot_orders(info: SimulatorInfo, stat: str = 'quantity', rolling: int = 1, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.title('Book Orders') if rolling == 1 else plt.title(f'Book Orders (MA {rolling})')
    plt.xlabel('Iterations')
    plt.ylabel(stat)
    v1 = [v[stat]['bid'] for v in info.orders]
    v2 = [v[stat]['ask'] for v in info.orders]
    plt.plot(range(rolling, len(v1)), math.rolling(v1, rolling), label='bid', color='green')
    plt.plot(range(rolling, len(v2)), math.rolling(v2, rolling), label='ask', color='red')
    plt.legend()
    plt.show()


def plot_volatility_price(info: SimulatorInfo, window: int = 5, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.title(f'Stock Price Volatility (window {window})')
    plt.xlabel('Iterations')
    plt.ylabel('Price Volatility')
    volatility = info.price_volatility(window)
    plt.plot(range(window, len(volatility) + window), volatility, color='black')
    plt.show()


def plot_volatility_return(info: SimulatorInfo, window: int = 5, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.title(f'Stock Return Volatility (window {window})')
    plt.xlabel('Iterations')
    plt.ylabel('Return Volatility')
    volatility = info.return_volatility(window)
    plt.plot(range(window, len(volatility) + window), volatility, color='black')
    plt.show()


def plot_liquidity(info: SimulatorInfo, rolling: int = 1, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.title('Liquidity') if rolling == 1 else plt.title(f'Liquidity (MA {rolling})')
    plt.xlabel('Iterations')
    plt.ylabel('Spread / avg. Price')
    plt.plot(info.liquidity(rolling), color='black')
    plt.show()


def plot_price_trajectories_all(prices_arr: np.ndarray, max_paths: int = 500, figsize=(10, 6), alpha: float = 0.05):
    """
    Plot individual price trajectories overlaid.
    :param prices_arr: ndarray of shape (n_sims, T)
    :param max_paths: plot at most this many paths
    :param figsize: matplotlib figure size
    :param alpha: line transparency
    """
    if prices_arr is None or len(prices_arr) == 0:
        return
    n = min(max_paths, prices_arr.shape[0])
    import matplotlib.pyplot as _plt
    _plt.figure(figsize=figsize)
    for path in prices_arr[:n]:
        _plt.plot(path, alpha=alpha)
    _plt.title(f'All price trajectories (first {n} simulations)')
    _plt.xlabel('Tick')
    _plt.ylabel('Price')
    _plt.tight_layout()
    _plt.show()


def plot_price_band(prices_arr: np.ndarray, q_low: float = 5, q_high: float = 95, figsize=(10, 5)):
    """
    Plot mean price with percentile band across simulations.
    :param prices_arr: ndarray of shape (n_sims, T)
    :param q_low: lower percentile for band
    :param q_high: upper percentile for band
    :param figsize: matplotlib figure size
    """
    if prices_arr is None or len(prices_arr) == 0:
        return
    import matplotlib.pyplot as _plt
    mean_path = np.nanmean(prices_arr, axis=0)
    q_lo = np.nanpercentile(prices_arr, q_low, axis=0)
    q_hi = np.nanpercentile(prices_arr, q_high, axis=0)
    T = mean_path.shape[0]
    xs = np.arange(T)
    _plt.figure(figsize=figsize)
    _plt.plot(xs, mean_path, label='Mean price')
    _plt.fill_between(xs, q_lo, q_hi, alpha=0.2, label=f'{q_low}–{q_high}%')
    _plt.title('Average price with percentile band')
    _plt.xlabel('Tick')
    _plt.ylabel('Price')
    _plt.legend()
    _plt.tight_layout()
    _plt.show()