from AgentBasedModel.utils import Order, OrderList
from AgentBasedModel.utils.math import exp, mean, _norm_cdf
import random
import math
from collections import deque
from types import SimpleNamespace
from typing import Optional


class ExchangeAgent:
    """
    ExchangeAgent implements automatic orders handling within the order book. It supports limit orders,
    market orders, cancel orders, returns current spread prices and volumes.
    """
    id = 0

    def __init__(self, price: float or int = 100, std: float or int = 25, volume: int = 1000, rf: float = 5e-4,
                 transaction_cost: float = 0, lot_min: int = 1, lot_max: int = 1000):
        """
        Initialization parameters
        :param price: stock initial price
        :param std: standard deviation of order prices in book
        :param volume: number of orders in book
        :param rf: risk-free rate (interest rate for cash holdings of agents)
        :param transaction_cost: cost that is paid on each successful deal
        """
        self.name = f'ExchangeAgent{self.id}'
        ExchangeAgent.id += 1

        self.order_book = {'bid': OrderList('bid'), 'ask': OrderList('ask')}
        self.dividend_book = list()  # list of future dividends
        self.risk_free = rf
        self.transaction_cost = transaction_cost
        self.lot_min = int(lot_min)
        self.lot_max = int(lot_max)
        self._fill_book(price, std, volume, rf * price)

    def generate_dividend(self):
        """
        Generate time series on future dividends.
        """
        # Generate future dividend
        d = self.dividend_book[-1] * self._next_dividend()
        self.dividend_book.append(max(d, 0))  # dividend > 0
        self.dividend_book.pop(0)

    def _fill_book(self, price, std, volume, div: float = 0.05):
        """
        Fill order book with random orders. Fill dividend book with n future dividends.
        """
        # Order book
        prices1 = [round(random.normalvariate(price - std, std), 1) for _ in range(volume // 2)]
        prices2 = [round(random.normalvariate(price + std, std), 1) for _ in range(volume // 2)]
        quantities = [random.randint(self.lot_min, self.lot_max) for _ in range(volume)]

        for (p, q) in zip(sorted(prices1 + prices2), quantities):
            if p > price:
                order = Order(round(p, 1), q, 'ask', None)
                self.order_book['ask'].append(order)
            else:
                order = Order(p, q, 'bid', None)
                self.order_book['bid'].push(order)

        # Dividend book
        for i in range(100):
            self.dividend_book.append(max(div, 0))  # dividend > 0
            div *= self._next_dividend()

    def _clear_book(self):
        """
        Clears glass from orders with 0 qty.

        complexity O(n)

        :return: void
        """
        self.order_book['bid'] = OrderList.from_list([order for order in self.order_book['bid'] if order.qty > 0])
        self.order_book['ask'] = OrderList.from_list([order for order in self.order_book['ask'] if order.qty > 0])

    def spread(self) -> dict or None:
        """
        :return: {'bid': float, 'ask': float}
        """
        if self.order_book['bid'] and self.order_book['ask']:
            return {'bid': self.order_book['bid'].first.price, 'ask': self.order_book['ask'].first.price}
        return None

    def spread_volume(self) -> dict or None:
        """
        :return: {'bid': float, 'ask': float}
        """
        if self.order_book['bid'] and self.order_book['ask']:
            return {'bid': self.order_book['bid'].first.qty, 'ask': self.order_book['ask'].first.qty}
        return None

    def price(self) -> float or None:
        spread = self.spread()
        if spread:
            return round((spread['bid'] + spread['ask']) / 2, 1)
        raise Exception(f'Price cannot be determined, since no orders either bid or ask')

    def dividend(self, access: int = None) -> list or float:
        """
        Returns current dividend payment value. If called by a trader, returns n future dividends
        given information access.
        """
        if access is None:
            return self.dividend_book[0]
        return self.dividend_book[:access]

    @classmethod
    def _next_dividend(cls, std=5e-3):
        return exp(random.normalvariate(0, std))

    def limit_order(self, order: Order):
        """
        Executes limit order, fulfilling orders if on other side of spread

        :return: void
        """
        bid, ask = self.spread().values()
        t_cost = self.transaction_cost
        if not bid or not ask:
            return

        if order.order_type == 'bid':
            if order.price >= ask:
                order = self.order_book['ask'].fulfill(order, t_cost)
            if order.qty > 0:
                self.order_book['bid'].insert(order)
            return

        elif order.order_type == 'ask':
            if order.price <= bid:
                order = self.order_book['bid'].fulfill(order, t_cost)
            if order.qty > 0:
                self.order_book['ask'].insert(order)

    def market_order(self, order: Order) -> Order:
        """
        Executes market order, fulfilling orders on the other side of spread

        :return: Order
        """
        t_cost = self.transaction_cost
        if order.order_type == 'bid':
            order = self.order_book['ask'].fulfill(order, t_cost)
        elif order.order_type == 'ask':
            order = self.order_book['bid'].fulfill(order, t_cost)
        return order

    def cancel_order(self, order: Order):
        """
        Cancel order from order book

        :return: void
        """
        if order.order_type == 'bid':
            self.order_book['bid'].remove(order)
        elif order.order_type == 'ask':
            self.order_book['ask'].remove(order)


class Trader:
    id = 0

    def __init__(self, market: ExchangeAgent, cash: float or int, assets: int = 0):
        """
        Trader that is activated on call to perform action.

        :param market: link to exchange agent
        :param cash: trader's cash available
        :param assets: trader's number of shares hold
        """
        self.type = 'Unknown'
        self.name = f'Trader{self.id}'
        self.id = Trader.id
        Trader.id += 1

        self.market = market
        self.orders = list()

        self.cash = cash
        self.assets = assets
        self.last_order = None  # will store SimpleNamespace(side, qty, price) for logging

    def __str__(self) -> str:
        return f'{self.name} ({self.type})'

    def equity(self):
        price = self.market.price() if self.market.price() is not None else 0
        return self.cash + self.assets * price

    def _buy_limit(self, quantity, price):
        order = Order(round(price, 1), round(quantity), 'bid', self)
        self.orders.append(order)
        self.last_order = SimpleNamespace(side='BUY_LMT', qty=int(round(quantity)), price=float(round(price, 1)))
        self.market.limit_order(order)

    def _sell_limit(self, quantity, price):
        order = Order(round(price, 1), round(quantity), 'ask', self)
        self.orders.append(order)
        self.last_order = SimpleNamespace(side='SELL_LMT', qty=int(round(quantity)), price=float(round(price, 1)))
        self.market.limit_order(order)

    def _buy_market(self, quantity) -> int:
        """
        :return: quantity unfulfilled
        """
        if not self.market.order_book['ask']:
            return quantity
        order = Order(self.market.order_book['ask'].last.price, round(quantity), 'bid', self)
        result = self.market.market_order(order).qty
        try:
            sp = self.market.spread() or {}
            px = float(sp.get('ask', self.market.price() or 0.0))
        except Exception:
            px = float(self.market.price() or 0.0)
        self.last_order = SimpleNamespace(side='BUY', qty=int(round(quantity)), price=px)
        return result

    def _sell_market(self, quantity) -> int:
        """
        :return: quantity unfulfilled
        """
        if not self.market.order_book['bid']:
            return quantity
        order = Order(self.market.order_book['bid'].last.price, round(quantity), 'ask', self)
        result = self.market.market_order(order).qty
        try:
            sp = self.market.spread() or {}
            px = float(sp.get('bid', self.market.price() or 0.0))
        except Exception:
            px = float(self.market.price() or 0.0)
        self.last_order = SimpleNamespace(side='SELL', qty=int(round(quantity)), price=px)
        return result

    def _cancel_order(self, order: Order):
        self.market.cancel_order(order)
        self.orders.remove(order)


class Random(Trader):
    """
    Random creates noisy orders to recreate trading in real environment.
    """
    def __init__(self, market: ExchangeAgent, cash: float or int, assets: int = 0):
        super().__init__(market, cash, assets)
        self.type = 'Random'

    @staticmethod
    def draw_delta(std: float or int = 2.5):
        lamb = 1 / std
        return random.expovariate(lamb)

    @staticmethod
    def draw_price(order_type, spread: dict, std: float or int = 2.5) -> float:
        """
        Draw price for limit order of Noise Agent. The price is calculated as:
        1) 35% - within the spread - uniform distribution
        2) 65% - out of the spread - delta from best price is exponential distribution r.v.
        """
        random_state = random.random()  # Determines IN spread OR OUT of spread

        # Within the spread
        if random_state < .35:
            return random.uniform(spread['bid'], spread['ask'])

        # Out of spread
        else:
            delta = Random.draw_delta(std)
            if order_type == 'bid':
                return spread['bid'] - delta
            if order_type == 'ask':
                return spread['ask'] + delta

    @staticmethod
    def draw_quantity(a=1, b=1000) -> float:
        """
        Draw random quantity to buy from uniform distribution.

        :param a: minimal quantity
        :param b: maximal quantity
        :return: quantity for order
        """
        return random.randint(a, b)

    def call(self):
        spread = self.market.spread()
        if spread is None:
            return

        random_state = random.random()

        if random_state > .5:
            order_type = 'bid'
        else:
            order_type = 'ask'

        random_state = random.random()
        # Market order
        if random_state > .85:
            quantity = self.draw_quantity()
            if order_type == 'bid':
                self._buy_market(quantity)
            elif order_type == 'ask':
                self._sell_market(quantity)

        # Limit order
        elif random_state > .5:
            price = self.draw_price(order_type, spread)
            quantity = self.draw_quantity()
            if order_type == 'bid':
                self._buy_limit(quantity, price)
            elif order_type == 'ask':
                self._sell_limit(quantity, price)

        # Cancellation order
        elif random_state < .35:
            if self.orders:
                order_n = random.randint(0, len(self.orders) - 1)
                self._cancel_order(self.orders[order_n])


class Fundamentalist(Trader):
    """
    Fundamentalist traders strictly believe in the information they receive. If they find an ask
    order with a price lower or a bid order with a price higher than their estimated present
    value, i.e. E(V|Ij,k), they accept the limit order, otherwise they put a new limit order
    between the former best bid and best ask prices.
    """
    def __init__(self, market: ExchangeAgent, cash: float or int, assets: int = 0, access: int = 1):
        """
        :param market: exchange agent link
        :param cash: number of cash
        :param assets: number of assets
        :param access: number of future dividends informed
        """
        super().__init__(market, cash, assets)
        self.type = 'Fundamentalist'
        self.access = access

    @staticmethod
    def evaluate(dividends: list, risk_free: float):
        """
        Evaluate stock using constant dividend model.
        """
        divs = dividends  # expected value of future dividends
        r = risk_free  # risk-free rate

        perp = divs[-1] / r / (1 + r)**(len(divs) - 1)  # perpetual payments
        known = sum([divs[i] / (1 + r)**(i + 1) for i in range(len(divs) - 1)]) if len(divs) > 1 else 0
        return known + perp

    @staticmethod
    def draw_quantity(pf, p, gamma: float = 1e-4):
        q = round(abs(pf - p) / p / gamma)
        return min(q, 1000)

    def call(self):
        pf = round(self.evaluate(self.market.dividend(self.access), self.market.risk_free), 1)  # fundamental price
        p = self.market.price()
        spread = self.market.spread()
        t_cost = self.market.transaction_cost

        if spread is None:
            return

        random_state = random.random()
        qty = Fundamentalist.draw_quantity(pf, p)  # quantity to buy
        if not qty:
            return

        # Limit or Market order
        if random_state > .45:
            random_state = random.random()

            ask_t = round(spread['ask'] * (1 + t_cost), 1)
            bid_t = round(spread['bid'] * (1 - t_cost), 1)

            if pf >= ask_t:
                if random_state > .5:
                    self._buy_market(qty)
                else:
                    self._sell_limit(qty, (pf + Random.draw_delta()) * (1 + t_cost))

            elif pf <= bid_t:
                if random_state > .5:
                    self._sell_market(qty)
                else:
                    self._buy_limit(qty, (pf - Random.draw_delta()) * (1 - t_cost))

            elif ask_t > pf > bid_t:
                if random_state > .5:
                    self._buy_limit(qty, (pf - Random.draw_delta()) * (1 - t_cost))
                else:
                    self._sell_limit(qty, (pf + Random.draw_delta()) * (1 + t_cost))

        # Cancel order
        else:
            if self.orders:
                self._cancel_order(self.orders[0])


class Chartist(Trader):
    """
    Chartist traders are searching for trends in the price movements. Each trader has sentiment - opinion
    about future price movement (either increasing, or decreasing). Based on sentiment trader either
    buys stock or sells. Sentiment revaluation happens at the end of each iteration based on opinion
    propagation among other chartists, current price changes.
    """
    def __init__(self, market: ExchangeAgent, cash: float or int, assets: int = 0):
        """
        :param market: exchange agent link
        :param cash: number of cash
        :param assets: number of assets
        """
        super().__init__(market, cash, assets)
        self.type = 'Chartist'
        self.sentiment = 'Optimistic' if random.random() > .5 else 'Pessimistic'

    def call(self):
        """
        If 'steps' consecutive steps of upward (downward) price movements -> buy (sell) market order. If there are no
        such trend, act as random trader placing only limit orders.
        """
        random_state = random.random()
        t_cost = self.market.transaction_cost
        spread = self.market.spread()

        if self.sentiment == 'Optimistic':
            # Market order
            if random_state > .85:
                self._buy_market(Random.draw_quantity())
            # Limit order
            elif random_state > .5:
                self._buy_limit(Random.draw_quantity(), Random.draw_price('bid', spread) * (1 - t_cost))
            # Cancel order
            elif random_state < .35:
                if self.orders:
                    self._cancel_order(self.orders[-1])
        elif self.sentiment == 'Pessimistic':
            # Market order
            if random_state > .85:
                self._sell_market(Random.draw_quantity())
            # Limit order
            elif random_state > .5:
                self._sell_limit(Random.draw_quantity(), Random.draw_price('ask', spread) * (1 + t_cost))
            # Cancel order
            elif random_state < .35:
                if self.orders:
                    self._cancel_order(self.orders[-1])

    def change_sentiment(self, info, a1=1, a2=1, v1=.1):
        """
        Change sentiment

        :param info: SimulatorInfo
        :param a1: importance of chartists opinion
        :param a2: importance of current price changes
        :param v1: frequency of revaluation of opinion for sentiment
        """
        n_traders = len(info.traders)  # number of all traders
        n_chartists = sum([tr_type == 'Chartist' for tr_type in info.types[-1].values()])
        n_optimistic = sum([tr_type == 'Optimistic' for tr_type in info.sentiments[-1].values()])
        n_pessimists = sum([tr_type == 'Pessimistic' for tr_type in info.sentiments[-1].values()])

        dp = info.prices[-1] - info.prices[-2] if len(info.prices) > 1 else 0  # price derivative
        p = self.market.price()  # market price
        x = (n_optimistic - n_pessimists) / n_chartists

        U = a1 * x + a2 / v1 * dp / p
        if self.sentiment == 'Optimistic':
            prob = v1 * n_chartists / n_traders * exp(U)
            if prob > random.random():
                self.sentiment = 'Pessimistic'

        elif self.sentiment == 'Pessimistic':
            prob = v1 * n_chartists / n_traders * exp(-U)
            if prob > random.random():
                self.sentiment = 'Optimistic'

        # print('sentiment', prob)


class Universalist(Fundamentalist, Chartist):
    """
    Universalist mixes Fundamentalist, Chartist trading strategies, and allows to change from
    one strategy to another.
    """
    def __init__(self, market: ExchangeAgent, cash: float or int, assets: int = 0, access: int = 1):
        """
        :param market: exchange agent link
        :param cash: number of cash
        :param assets: number of assets
        :param access: number of future dividends informed
        """
        super().__init__(market, cash, assets)
        self.type = 'Chartist' if random.random() > .5 else 'Fundamentalist'  # randomly decide type
        self.sentiment = 'Optimistic' if random.random() > .5 else 'Pessimistic'  # sentiment about trend (Chartist)
        self.access = access  # next n dividend payments known (Fundamentalist)

    def call(self):
        """
        Call one of parents' methods depending on what type it is currently set.
        """
        if self.type == 'Chartist':
            Chartist.call(self)
        elif self.type == 'Fundamentalist':
            Fundamentalist.call(self)

    def change_strategy(self, info, a1=1, a2=1, a3=1, v1=.1, v2=.1, s=.1):
        """
        Change strategy or sentiment

        :param info: SimulatorInfo
        :param a1: importance of chartists opinion
        :param a2: importance of current price changes
        :param a3: importance of fundamentalist profit
        :param v1: frequency of revaluation of opinion for sentiment
        :param v2: frequency of revaluation of opinion for strategy
        :param s: importance of fundamental value opportunities
        """
        # Gather variables
        n_traders = len(info.traders)  # number of all traders
        n_fundamentalists = sum([tr.type == 'Fundamentalist' for tr in info.traders.values()])
        n_optimistic = sum([tr.sentiment == 'Optimistic' for tr in info.traders.values() if tr.type == 'Chartist'])
        n_pessimists = sum([tr.sentiment == 'Pessimistic' for tr in info.traders.values() if tr.type == 'Chartist'])

        dp = info.prices[-1] - info.prices[-2] if len(info.prices) > 1 else 0  # price derivative
        p = self.market.price()  # market price
        pf = self.evaluate(self.market.dividend(self.access), self.market.risk_free)  # fundamental price
        r = pf * self.market.risk_free  # expected dividend return
        R = mean(info.returns[-1].values())  # average return in economy

        # Change sentiment
        if self.type == 'Chartist':
            Chartist.change_sentiment(self, info, a1, a2, v1)

        # Change strategy
        U1 = max(-100, min(100, a3 * ((r + 1 / v2 * dp) / p - R - s * abs((pf - p) / p))))
        U2 = max(-100, min(100, a3 * (R - (r + 1 / v2 * dp) / p - s * abs((pf - p) / p))))

        if self.type == 'Chartist':
            if self.sentiment == 'Optimistic':
                prob = v2 * n_optimistic / (n_traders * exp(U1))
                if prob > random.random():
                    self.type = 'Fundamentalist'
            elif self.sentiment == 'Pessimistic':
                prob = v2 * n_pessimists / (n_traders * exp(U2))
                if prob > random.random():
                    self.type = 'Fundamentalist'

        elif self.type == 'Fundamentalist':
            prob = v2 * n_fundamentalists / (n_traders * exp(-U1))
            if prob > random.random() and self.sentiment == 'Pessimistic':
                self.type = 'Chartist'
                self.sentiment = 'Optimistic'

            prob = v2 * n_fundamentalists / (n_traders * exp(-U2))
            if prob > random.random() and self.sentiment == 'Optimistic':
                self.type = 'Chartist'
                self.sentiment = 'Pessimistic'


class MarketMaker(Trader):
    """
    MarketMaker creates limit orders on both sides of the spread trying to gain on
    spread between bid and ask prices, and maintain its assets to cash ratio in balance.
    """

    def __init__(self, market: ExchangeAgent, cash: float, assets: int = 0, softlimit: int = 10000):
        super().__init__(market, cash, assets)
        self.type = 'Market Maker'
        self.softlimit = softlimit
        self.ul = softlimit
        self.ll = -softlimit
        self.panic = False

    def call(self):
        # Clear previous orders
        for order in self.orders.copy():
            self._cancel_order(order)

        spread = self.market.spread()

        # Calculate bid and ask volume
        bid_volume = max(0, int(self.ul - 1 - self.assets))
        ask_volume = max(0, int(self.assets - self.ll - 1))

        # If in panic state we only either sell or buy to get back toward the middle of the inventory band
        if bid_volume == 0 or ask_volume == 0:
            self.panic = True
            mid_inv = int((self.ul + self.ll) // 2)
            if ask_volume == 0:
                # too few shares available to sell → buy back toward middle
                qty = int(max(0, mid_inv - self.assets))
                if qty > 0:
                    self._buy_market(qty)
            if bid_volume == 0:
                # no capacity to buy more → sell down toward middle
                qty = int(max(0, self.assets - mid_inv))
                if qty > 0:
                    self._sell_market(qty)
        else:
            self.panic = False
            base_offset = -((spread['ask'] - spread['bid']) * (self.assets / self.softlimit))  # Price offset
            self._buy_limit(int(bid_volume), spread['bid'] - base_offset - .1)   # BID
            self._sell_limit(int(ask_volume), spread['ask'] + base_offset + .1)  # ASK


class NoHedger(Trader):
    """
    Baseline agent: does nothing (no hedging/trading), short N European calls.
    Strike is taken from the market mid at the moment of selling.

    Attributes
    ----------
    strike : float or None
        Strike set when the option(s) are sold (None before selling).
    premium : float
        Premium per option received when selling.
    n_options : int
        Number of options sold (default 1).
    pnl : float or None
        Total option P&L at expiry: n_options * (premium - max(S_T - K, 0)).
    has_sold : bool
        True once the options have been sold.
    """
    def __init__(self, market, premium=0.0, cash=1, n_options=1000, sell_immediately=False):
        super().__init__(market, cash=cash, assets=0)
        self.type = 'NoHedger'
        self.strike = None
        self.premium = float(premium)
        self.n_options = int(n_options)
        self.pnl = None
        self.has_sold = False

        if sell_immediately:
            self.sell_option(premium=self.premium, n_options=self.n_options)

    def call(self):
        """No trading / hedging."""
        return

    def sell_option(self, premium=0.0, n_options=1):
        """
        Sell N calls now: strike = current mid, receive premium * N once.
        Safe to call only once; further calls are ignored.
        """
        if self.has_sold:
            return
        S0 = self.market.price()
        self.strike = float(S0)
        self.premium = float(premium)
        self.n_options = int(n_options)
        self.has_sold = True

    def settle_option(self):
        """
        Called by expiry event on last tick. Computes total payoff and realizes cash outflow.
        """
        if not self.has_sold:
            self.pnl = 0.0
            self.per_option_pnl = 0.0
            self.settle_price = None
            return
        S_T = self.market.price()
        self.settle_price = S_T
        payoff = max(S_T - self.strike, 0.0)
        self.per_option_pnl = self.premium - payoff
        self.pnl = self.n_options * self.per_option_pnl


class DeltaHedger(Trader):
    """
    Sells N European calls and delta-hedges with stock using Black–Scholes.
    Uses a rolling realized volatility estimated from the last `vol_window` ticks (default 30).

    Inspect after run:
      strike, n_options, t_sell, option_pnl, hedge_pnl_total, total_pnl,
      settle_price, last_delta, last_sigma_annual
    """

    def __init__(
        self,
        market,
        *,
        premium=0.0,
        n_options=1000,
        expiry_it=None,            # REQUIRED for time-to-maturity
        # --- realized vol settings ---
        vol_window=30,             # "30 days" = last 30 ticks
        steps_per_year=252,
        sigma_initial_annual=0.20, # used until the window fills
        sigma_floor_annual=0.02,   # minimum annualized vol to avoid 0
        sigma_cap_annual=3.00,     # sanity cap
        # --- rates ---
        r_annual=None,             # if None, implied from exchange.risk_free per step
        # --- execution ---
        sell_immediately=False,
        cash=0.0,
        inventory_clip: Optional[int] = None,
        trade_threshold: int = 1,
        rebalance_every: int = 1,
    ):
        super().__init__(market, cash=cash, assets=0)
        self.type = 'DeltaHedger'

        # Option contract setup
        self.premium = float(premium)
        self.n_options = int(n_options)
        self.strike = None
        self.has_sold = False

        # Time / market params
        self.expiry_it = expiry_it
        self.steps_per_year = int(steps_per_year)

        # Rolling realized volatility
        self.vol_window = int(vol_window)
        self.price_hist = deque(maxlen=self.vol_window + 1)  # store prices to compute vol over last 30 steps
        self.sigma_initial_annual = float(sigma_initial_annual)
        self.sigma_floor_annual = float(sigma_floor_annual)
        self.sigma_cap_annual = float(sigma_cap_annual)
        self.last_sigma_annual = self.sigma_initial_annual

        # Rate
        if r_annual is None:
            rf_step = float(getattr(self.market, "risk_free", 0.0))
            self.r_annual = (1.0 + rf_step) ** self.steps_per_year - 1.0
        else:
            self.r_annual = float(r_annual)

        # Bookkeeping
        self.t_sell = None
        self.equity_at_sell = None
        self.option_pnl = None
        self.hedge_pnl_total = None
        self.total_pnl = None
        self.settle_price = None
        self.last_delta = 0.0

        # --- logging / step P&L ---
        self.trade_log = []            # list of dicts per executed trade
        self.hedge_pnl_steps = []      # equity change caused by trades this tick
        self.hedge_pnl_cum = 0.0       # running sum of hedge_pnl_steps

        # Execution dampers
        self.inventory_clip = inventory_clip
        self.trade_threshold = int(trade_threshold)
        self.rebalance_every = int(rebalance_every)

        # Internal tick counter aligned with simulator callbacks
        self._tick = -1

        if sell_immediately:
            self.sell_option(current_it=0)

    # ---------- helpers ----------

    def _update_price_hist(self):
        """Push current mid price to the rolling history."""
        try:
            S = float(self.market.price())
            self.price_hist.append(S)
        except Exception:
            pass

    def _realized_sigma_annual(self) -> float:
        """
        Compute annualized sigma from last `vol_window` ticks’ log returns.
        If insufficient data, use the last known or initial sigma.
        """
        if len(self.price_hist) >= self.vol_window + 1:
            # log returns over the window
            # r_i = ln(S_i/S_{i-1}), i = 1..n
            logs = []
            prev = self.price_hist[0]
            for i in range(1, len(self.price_hist)):
                cur = self.price_hist[i]
                # guard tiny or zero prices
                prev_c = max(prev, 1e-12)
                cur_c = max(cur,  1e-12)
                logs.append(math.log(cur_c / prev_c))
                prev = cur
            # sample standard deviation
            n = len(logs)
            if n >= 2:
                mean = sum(logs) / n
                var = sum((x - mean) ** 2 for x in logs) / (n - 1)
                sigma_step = math.sqrt(max(var, 0.0))
                sigma_annual = sigma_step * math.sqrt(self.steps_per_year)
                sigma_annual = min(max(sigma_annual, self.sigma_floor_annual), self.sigma_cap_annual)
                self.last_sigma_annual = sigma_annual
                return sigma_annual

        # fallback
        return self.last_sigma_annual

    # ---------- lifecycle ----------

    def call(self):
        """Each tick: update realized vol, compute BS delta with time-to-maturity, hedge to nearest integer shares."""
        self._tick += 1

        # keep price history up-to-date regardless of selling state
        self._update_price_hist()

        if not self.has_sold or self.expiry_it is None:
            return
        if self._tick >= self.expiry_it:
            return

        # optional: rebalance only every k-th tick after sell
        if self.rebalance_every > 1 and self.t_sell is not None:
            steps_since_sell = self._tick - self.t_sell
            if steps_since_sell >= 0 and (steps_since_sell % self.rebalance_every) != 0:
                return

        # time to maturity (years)
        tau_steps = max(self.expiry_it - max(self._tick, self.t_sell or 0), 0)
        tau = tau_steps / float(self.steps_per_year)
        if tau <= 0.0:
            return

        S = float(self.market.price())
        K = float(self.strike)
        r = float(self.r_annual)
        sigma = self._realized_sigma_annual()
        sigma = max(sigma, 1e-8)

        # Black–Scholes delta for a call: N(d1)
        tau_sqrt = math.sqrt(max(tau, 1e-12))
        d1 = (math.log(max(S, 1e-12) / max(K, 1e-12)) + (r + 0.5 * sigma * sigma) * tau) / (sigma * tau_sqrt)
        delta = _norm_cdf(d1)
        self.last_delta = delta
        target = int(round(self.n_options * delta))
        if self.inventory_clip is not None:
            cap = int(self.inventory_clip)
            if target > cap:
                target = cap
            elif target < -cap:
                target = -cap
        assets_before = int(self.assets)
        equity_before = float(self.equity())
        S_exec = float(self.market.price())

        diff = target - int(self.assets)
        if abs(diff) < self.trade_threshold:
            return

        # execute
        if diff > 0:
            self._buy_market(quantity=diff)
            side = 'BUY'
            qty = int(diff)
        else:
            self._sell_market(quantity=abs(diff))
            side = 'SELL'
            qty = int(abs(diff))

        # fetch execution info from last_order (set in Trader helpers)
        exec_price = None
        try:
            if self.last_order is not None and getattr(self.last_order, 'price', None) is not None:
                exec_price = float(self.last_order.price)
            else:
                exec_price = float(self.market.price())
        except Exception:
            exec_price = float(self.market.price())

        # step hedge P&L as equity delta (captures trading costs and cash change on this tick)
        equity_after = float(self.equity())
        step_pnl = equity_after - equity_before
        self.hedge_pnl_steps.append(step_pnl)
        self.hedge_pnl_cum += step_pnl

        # store a compact trade record
        self.trade_log.append({
            "tick": int(self._tick),
            "S": float(self.market.price()),
            "tau": float(tau),
            "sigma_ann": float(sigma),
            "delta": float(delta),
            "target": int(target),
            "assets_before": int(assets_before),
            "side": side,
            "qty": int(qty),
            "exec_price": float(exec_price),
            "equity_before": float(equity_before),
            "equity_after": float(equity_after),
            "step_pnl": float(step_pnl),
            "hedge_pnl_cum": float(self.hedge_pnl_cum),
        })

    # ---------- option actions ----------

    def sell_option(self, *, premium=None, n_options=None, current_it=None):
        """Sell N calls now: strike = current mid; record sell time & baseline equity. No cash movement."""
        if self.has_sold:
            return
        if current_it is None:
            current_it = max(self._tick, 0)

        # ensure history contains a price at sell moment
        self._update_price_hist()

        self.strike = float(self.market.price())
        if premium is not None:
            self.premium = float(premium)
        if n_options is not None:
            self.n_options = int(n_options)
        self.t_sell = int(current_it)
        self.equity_at_sell = self.equity()
        self.has_sold = True

    def settle_option(self):
        """Record option P&L, hedging P&L, and total P&L at settlement time; no cash/assets changes."""
        if not self.has_sold:
            self.option_pnl = 0.0
            self.hedge_pnl_total = 0.0
            self.total_pnl = 0.0
            self.settle_price = None
            return

        S_T = float(self.market.price())
        self.settle_price = S_T
        payoff_per = max(S_T - float(self.strike), 0.0)
        self.option_pnl = self.n_options * (float(self.premium) - payoff_per)

        if self.equity_at_sell is None:
            self.equity_at_sell = self.equity()
        self.hedge_pnl_total = float(self.equity()) - float(self.equity_at_sell)

        # optional: consistency check value (sum of recorded step P&L)
        self.hedge_pnl_sum_steps = float(sum(self.hedge_pnl_steps)) if self.hedge_pnl_steps else 0.0

        self.total_pnl = self.option_pnl + self.hedge_pnl_total