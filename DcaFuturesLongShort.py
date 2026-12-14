from freqtrade.strategy import IStrategy
import talib.abstract as ta


class DcaFuturesLongShort(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "15m"
    startup_candle_count = 100
    can_short = True
    leverage_value = 3.0
    stake_amount_base = 5.0

    position_adjustment_enable = True
    max_entry_position_adjustment = 3
    dca_thresholds = [-0.0065, -0.02015, -0.0488]
    dca_multiplier = 2.0

    entry_limit_offset = 0.001
    stoploss = -0.10

    trailing_stop = True
    trailing_stop_positive = 0.0025
    trailing_stop_positive_offset = 0.006
    trailing_only_offset_is_reached = True

    exit_profit_only = True
    exit_profit_offset = 0.0
    minimal_roi = {"0": 100}

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    def populate_indicators(self, dataframe, metadata):
        srsi = ta.STOCHRSI(dataframe, timeperiod=14, fastk_period=3, fastd_period=3, fastd_matype=0)
        dataframe["fastk_rsi"] = srsi["fastk"]
        dataframe["fastd_rsi"] = srsi["fastd"]
        macd = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
        dataframe["macdhist"] = macd["macdhist"]
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        k = dataframe["fastk_rsi"]
        d = dataframe["fastd_rsi"]
        up = (k > d) & (k.shift(1) <= d.shift(1))
        down = (k < d) & (k.shift(1) >= d.shift(1))
        dataframe.loc[up & (k < 30) & (dataframe["macdhist"] > 0) & (dataframe["volume"] > 0),
                      ["enter_long", "enter_tag"]] = (1, "srsi_macd_long")
        dataframe.loc[down & (k > 70) & (dataframe["macdhist"] < 0) & (dataframe["volume"] > 0),
                      ["enter_short", "enter_tag"]] = (1, "srsi_macd_short")
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        k = dataframe["fastk_rsi"]
        d = dataframe["fastd_rsi"]
        up = (k > d) & (k.shift(1) <= d.shift(1))
        down = (k < d) & (k.shift(1) >= d.shift(1))
        dataframe.loc[down & (k > 70) & (dataframe["volume"] > 0), "exit_long"] = 1
        dataframe.loc[up & (k < 30) & (dataframe["volume"] > 0), "exit_short"] = 1
        return dataframe

    def custom_entry_price(self, pair, trade, current_time, proposed_rate, entry_tag, side, **kwargs):
        if side == "long":
            return proposed_rate * (1 - self.entry_limit_offset)
        return proposed_rate * (1 + self.entry_limit_offset)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        stake = self.stake_amount_base
        if min_stake and stake < min_stake:
            stake = min_stake
        return min(stake, max_stake)

    def leverage(self, pair, current_time, current_rate, proposed_leverage,
                 max_leverage, entry_tag, side, **kwargs):
        return min(self.leverage_value, max_leverage)

    def adjust_trade_position(self, trade, current_time, current_rate, current_profit,
                              min_stake, max_stake, **kwargs):
        dca_done = trade.nr_of_successful_entries - 1
        if dca_done >= self.max_entry_position_adjustment:
            return None
        if current_profit > self.dca_thresholds[dca_done]:
            return None
        stake = self.stake_amount_base * (self.dca_multiplier ** (dca_done + 1))
        if min_stake and stake < min_stake:
            stake = min_stake
        stake = min(stake, max_stake)
        return stake if stake > 0 else None
