# =============================================================================
#  DcaFuturesLongShort.py
#  Freqtrade strategy for FUTURES (long + short)
#
#  - Entries : StochRSI cross + MACD confirmation (long and short)
#  - Orders  : limit entries and limit exits (GTC)
#  - DCA     : up to N extra buys as the trade moves against you
#  - Stops   : hard stop loss + trailing stop
#  - Exits   : signal exits only when the trade is in profit
#
#  Install:  copy to  user_data/strategies/DcaFuturesLongShort.py
#  Run:      freqtrade trade --strategy DcaFuturesLongShort --config config.json
#  Test:     freqtrade backtesting --strategy DcaFuturesLongShort --timerange 20250101-
#
#  config.json must contain (example):
#    "trading_mode": "futures",
#    "margin_mode": "isolated",
#    "stake_currency": "USDT",
#    "stake_amount": "unlimited",      <- or a fixed number, see note in custom_stake_amount
#    "tradable_balance_ratio": 0.99,
#    "max_open_trades": 5,
#    "dry_run": true                   <- keep true until you have tested
# =============================================================================

from datetime import datetime
from typing import Optional

import talib.abstract as ta
from pandas import DataFrame
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy


class DcaFuturesLongShort(IStrategy):
    INTERFACE_VERSION = 3

    # =========================================================================
    #  EDITABLE SETTINGS  (change these first)
    # =========================================================================

    timeframe = "15m"
    startup_candle_count = 100

    # --- Futures ---
    can_short = True                 # allow short entries
    leverage_value = 3.0             # leverage used for every trade (capped by exchange max)

    # --- Amount per entry ---
    # Amount of stake currency (e.g. USDT) for the FIRST entry of every trade.
    # Example: 100.0 = 100 USDT margin per trade. Used as-is unless it is outside
    # the min/max the exchange allows.
    stake_amount_base = 5.0

    # --- DCA (position adjustment) ---
    position_adjustment_enable = True
    max_entry_position_adjustment = 3          # max number of extra DCA buys
    # Profit level (negative = price moved against you) that triggers each DCA buy.
    # Length must be >= max_entry_position_adjustment.
    # Here: DCA #1 at -3%, DCA #2 at -6%, DCA #3 at -9%.
    dca_thresholds = [-0.0065, -0.02015, -0.0488]
    # Each DCA buy = base stake * dca_multiplier ^ (DCA number).
    # 1.0 = same size every time. 1.5 = each buy is 1.5x the previous one.
    dca_multiplier = 2.0

    # --- Limit order pricing ---
    # Entry limit placed this far away from the current price (0.001 = 0.1%).
    # Long: placed slightly BELOW price. Short: placed slightly ABOVE price.
    entry_limit_offset = 0.001

    # --- Stop loss (hard) ---
    # Closes the trade if loss reaches this value. -0.10 = -10%.
    stoploss = -0.10

    # --- Trailing stop ---
    trailing_stop = True
    trailing_stop_positive = 0.0025             # trail 2% behind the best price
    trailing_stop_positive_offset = 0.006      # trailing only activates after +4% profit
    trailing_only_offset_is_reached = True

    # --- Exit rules ---
    # Signal exits (exit_long / exit_short) are only allowed when profit >= offset.
    # Stop loss and trailing stop still protect the trade when it is in loss.
    exit_profit_only = True
    exit_profit_offset = 0.0
    ignore_roi_if_entry_signal = False
    minimal_roi = {"0": 100}                  # effectively disabled; exits come from signals + trailing

    # --- Order types ---
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
        "stoploss_on_exchange_interval": 60,
    }
    order_time_in_force = {
        "entry": "GTC",
        "exit": "GTC",
    }

    # --- Indicator settings ---
    rsi_period = 14
    stoch_fastk_period = 3
    stoch_fastd_period = 3
    stoch_oversold = 30      # long entries below this
    stoch_overbought = 70    # short entries above this
    macd_fast = 12
    macd_slow = 26
    macd_signal = 9

    # =========================================================================
    #  INDICATORS
    # =========================================================================

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Stochastic RSI (computed on RSI values)
        stoch_rsi = ta.STOCHRSI(
            dataframe,
            timeperiod=self.rsi_period,
            fastk_period=self.stoch_fastk_period,
            fastd_period=self.stoch_fastd_period,
            fastd_matype=0,
        )
        dataframe["fastk_rsi"] = stoch_rsi["fastk"]
        dataframe["fastd_rsi"] = stoch_rsi["fastd"]

        # MACD
        macd = ta.MACD(
            dataframe,
            fastperiod=self.macd_fast,
            slowperiod=self.macd_slow,
            signalperiod=self.macd_signal,
        )
        dataframe["macd"] = macd["macd"]
        dataframe["macdsignal"] = macd["macdsignal"]
        dataframe["macdhist"] = macd["macdhist"]

        return dataframe

    # =========================================================================
    #  ENTRY / EXIT SIGNALS
    # =========================================================================

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        k = dataframe["fastk_rsi"]
        d = dataframe["fastd_rsi"]
        cross_up = (k > d) & (k.shift(1) <= d.shift(1))
        cross_down = (k < d) & (k.shift(1) >= d.shift(1))

        # LONG: StochRSI crosses up from oversold + MACD histogram positive
        long_cond = (
            cross_up
            & (k < self.stoch_oversold)
            & (dataframe["macdhist"] > 0)
            & (dataframe["volume"] > 0)
        )

        # SHORT: StochRSI crosses down from overbought + MACD histogram negative
        short_cond = (
            cross_down
            & (k > self.stoch_overbought)
            & (dataframe["macdhist"] < 0)
            & (dataframe["volume"] > 0)
        )

        dataframe.loc[long_cond, ["enter_long", "enter_tag"]] = (1, "srsi_macd_long")
        dataframe.loc[short_cond, ["enter_short", "enter_tag"]] = (1, "srsi_macd_short")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        k = dataframe["fastk_rsi"]
        d = dataframe["fastd_rsi"]
        cross_up = (k > d) & (k.shift(1) <= d.shift(1))
        cross_down = (k < d) & (k.shift(1) >= d.shift(1))

        # Close LONG when StochRSI turns down from overbought
        dataframe.loc[
            cross_down & (k > self.stoch_overbought) & (dataframe["volume"] > 0),
            "exit_long",
        ] = 1

        # Close SHORT when StochRSI turns up from oversold
        dataframe.loc[
            cross_up & (k < self.stoch_oversold) & (dataframe["volume"] > 0),
            "exit_short",
        ] = 1

        return dataframe

    # =========================================================================
    #  ORDER PRICING AND SIZING
    # =========================================================================

    def custom_entry_price(
        self,
        pair: str,
        trade: Optional[Trade],
        current_time: datetime,
        proposed_rate: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        # Limit entry price. Long buys a bit below market, short sells a bit above.
        if side == "long":
            return proposed_rate * (1 - self.entry_limit_offset)
        return proposed_rate * (1 + self.entry_limit_offset)

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        # EDIT HERE or change stake_amount_base at the top of the class.
        stake = self.stake_amount_base
        if min_stake and stake < min_stake:
            stake = min_stake
        if stake > max_stake:
            stake = max_stake
        return stake

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        return min(self.leverage_value, max_leverage)

    # =========================================================================
    #  DCA: add to a losing position at each threshold
    # =========================================================================

    def adjust_trade_position(
        self,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        min_stake: Optional[float],
        max_stake: float,
        current_entry_rate: float,
        current_exit_rate: float,
        current_entry_profit: float,
        current_exit_profit: float,
        **kwargs,
    ) -> Optional[float]:
        if not self.position_adjustment_enable:
            return None

        # nr_of_successful_entries includes the first entry, so DCAs done = count - 1
        dca_done = trade.nr_of_successful_entries - 1
        if dca_done >= self.max_entry_position_adjustment:
            return None

        # current_profit is already direction-aware: negative means losing for
        # both longs and shorts. Only DCA when the threshold is hit.
        if current_profit > self.dca_thresholds[dca_done]:
            return None

        stake = self.stake_amount_base * (self.dca_multiplier ** (dca_done + 1))

        if min_stake and stake < min_stake:
            stake = min_stake
        if stake > max_stake:
            stake = max_stake
        if stake <= 0:
            return None
        return stake
