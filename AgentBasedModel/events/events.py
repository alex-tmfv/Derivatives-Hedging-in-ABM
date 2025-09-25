from AgentBasedModel.simulator import Simulator
from AgentBasedModel.agents import Trader, Universalist, Fundamentalist, MarketMaker, NoHedger, DeltaHedger
from AgentBasedModel.utils.orders import Order
from itertools import chain


class Event:
    def __init__(self, it: int):
        self.it = it  # Activation it
        self.simulator = None

    def __repr__(self):
        return f'empty (it={self.it})'

    def call(self, it: int):
        if self.simulator is None:
            raise Exception('No simulator link found')
        if it != self.it:
            return True
        return False

    def link(self, simulator: Simulator):
        self.simulator = simulator
        return self


class FundamentalPriceShock(Event):
    def __init__(self, it: int, price_change: float):
        super().__init__(it)
        self.dp = price_change

    def __repr__(self):
        return f'fundamental price shock (it={self.it}, dp={self.dp})'

    def call(self, it: int):
        if super().call(it):
            return
        divs = self.simulator.exchange.dividend_book  # link to dividend book
        r = self.simulator.exchange.risk_free  # risk-free rate

        self.simulator.exchange.dividend_book = [div + self.dp * r for div in divs]


class MarketPriceShock(Event):
    def __init__(self, it: int, price_change: float):
        super().__init__(it)
        self.dp = round(price_change)

    def __repr__(self):
        return f'market price shock (it={self.it}, dp={self.dp})'

    def call(self, it: int):
        if super().call(it):
            return

        book = self.simulator.exchange.order_book
        for order in chain(*book.values()):
            order.price += round(self.dp, 1)


class LiquidityShock(Event):
    def __init__(self, it: int, volume_change: float):
        super().__init__(it)
        self.dv = round(volume_change)

    def __repr__(self):
        return f'liquidity shock (it={self.it}, dv={self.dv})'

    def call(self, it: int):
        if super().call(it):
            return
        exchange = self.simulator.exchange
        pseudo_trader = Trader(exchange, 1e6, int(1e4))
        if self.dv < 0:  # buy
            order = Order(exchange.order_book['ask'].last.price, abs(self.dv), 'bid', pseudo_trader)
        else:  # sell
            order = Order(exchange.order_book['bid'].last.price, abs(self.dv), 'ask', pseudo_trader)
        exchange.market_order(order)


class InformationShock(Event):
    def __init__(self, it, access: int):
        super().__init__(it)
        self.access = access

    def __repr__(self):
        return f'information shock (it={self.it}, access={self.access})'

    def call(self, it: int):
        if super().call(it):
            return
        for trader in self.simulator.traders:
            if type(trader) in (Universalist, Fundamentalist):
                trader.access = self.access


class MarketMakerIn(Event):
    def __init__(self, it, cash: float = 10**3, assets: int = 0, softlimit: int = 100):
        super().__init__(it)
        self.cash = cash
        self.assets = assets
        self.softlimit = softlimit

    def __repr__(self):
        return f'mm in (it={self.it}, softlimit={self.softlimit})'

    def call(self, it: int):
        if super().call(it):
            return

        maker = MarketMaker(self.simulator.exchange, self.cash, self.assets, self.softlimit)
        self.simulator.traders.append(maker)


class MarketMakerOut(Event):
    def __init__(self, it):
        super().__init__(it)

    def __repr__(self):
        return f'mm out (it={self.it})'

    def call(self, it: int):
        if super().call(it):
            return

        self.simulator.traders = [tr for tr in self.simulator.traders if type(tr) != MarketMaker]


class TransactionCost(Event):
    def __init__(self, it, cost):
        super().__init__(it)
        self.cost = cost

    def __repr__(self):
        return f'transaction cost (it={self.it}, cost={self.cost}%)'

    def call(self, it: int):
        if super().call(it):
            return

        self.simulator.exchange.transaction_cost = self.cost

# new generic event
class OptionsSell(Event):
    """
    At iteration `it`, instruct one or more option sellers (NoHedger, DeltaHedger, etc.)
    to sell N calls. Strike is set to the current market mid at that time.
    Only sets bookkeeping (no cash movement).

    Works with any object that implements:
        sell_option(premium: float = ..., n_options: int = ..., current_it: int = ...)
    """
    def __init__(self, it, sellers, premium=0.0, n_options=None):
        super().__init__(it)
        # accept single seller or iterable
        if isinstance(sellers, (list, tuple, set)):
            self.sellers = list(sellers)
        else:
            self.sellers = [sellers]
        self.premium = float(premium)
        self.n_options = n_options  # if None, each seller keeps its own default

    def call(self, it):
        # Respect base Event timing semantics
        if super().call(it):  # if base says "not our tick" (or already fired), exit
            return

        for seller in self.sellers:
            if not hasattr(seller, "sell_option"):
                continue  # skip things that aren't option sellers

            # Build kwargs; keep per-seller n_options if not provided
            kwargs = {"premium": self.premium, "current_it": it}
            if self.n_options is not None:
                kwargs["n_options"] = self.n_options

            # Backward-compatible call in case seller doesn't accept current_it
            try:
                seller.sell_option(**kwargs)
            except TypeError:
                kwargs.pop("current_it", None)
                seller.sell_option(**kwargs)


class OptionsExpiry(Event):
    """
    Settles a list of NoHedger agents at iteration `it`.
    For each seller: P&L = n * (premium - max(S_T - K, 0)), and cash reduced by the payoff.
    """
    def __init__(self, it, sellers):
        super().__init__(it)
        if isinstance(sellers, (list, tuple, set)):
            self.sellers = list(sellers)
        else:
            self.sellers = [sellers]

    def call(self, it):
        if super().call(it):  # only fire once, at scheduled tick
            return
        for s in self.sellers:
            if isinstance(s, NoHedger) and hasattr(s, "settle_option"):
                s.settle_option()