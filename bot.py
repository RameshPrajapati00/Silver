import os
import time
import argparse
import logging
from datetime import datetime, timedelta

from dotenv import load_dotenv
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import ta

load_dotenv()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CONFIG = {
    # Account & Symbol
    "symbol":           "XAGUSD",
    "magic_number":     20240101,          # Unique ID for this bot's orders

    # Strategy selection: "ema", "bbands", or "combined"
    "strategy":         "combined",

    # EMA Crossover settings
    "ema_fast":         20,
    "ema_slow":         50,
    "ema_timeframe":    mt5.TIMEFRAME_H1,  # 1-hour chart

    # Bollinger Bands + RSI settings
    "bb_period":        20,
    "bb_std":           2.0,
    "rsi_period":       14,
    "rsi_overbought":   70,
    "rsi_oversold":     30,
    "bb_timeframe":     mt5.TIMEFRAME_H1,

    # Risk management
    "account_balance":  2000.0,            # Starting balance (£)
    "risk_per_trade":   0.015,             # 1.5% risk per trade
    "reward_ratio":     2.0,               # 1:2 risk:reward
    "max_open_trades":  3,
    "daily_loss_limit": 0.05,              # Stop trading if down 5% today

    # Sessions to trade (UTC hours) — London + NY overlap
    "trade_sessions": [
        (7, 12),   # London open
        (12, 17),  # NY open / London-NY overlap
    ],

    # Paper trading (no real orders sent)
    "paper_mode":       True,

    # cTrader settings from environment
    "CTRADER_ENABLED":      os.getenv("CTRADER_ENABLED", "False").lower() in ("1", "true", "yes"),
    "CTRADER_CLIENT_ID":     os.getenv("CTRADER_CLIENT_ID", "26022_ugp8PZmpELdQGAYL20SUDDNK0YmaiLziF2pr8rdUdI5uNk5nm9"),
    "CTRADER_CLIENT_SECRET": os.getenv("CTRADER_CLIENT_SECRET", "2SGlHMd1T5vXKrATNAfCIh9Mlq9SQ4QXkBbEk6q4gN9uu7YZ9l"),
    "CTRADER_ACCESS_TOKEN":  os.getenv("CTRADER_ACCESS_TOKEN", "f3EGjOTi76vAyV6uFB2-tjucL_cL1uKAvGLNEW4ggCw"),
    "CTRADER_REFRESH_TOKEN": os.getenv("CTRADER_REFRESH_TOKEN", "00sju6TXnQy_giy5KZC4QXkBbEk6q4gN9uu7YZ9l"),
    "CTRADER_ACCOUNT_ID":    os.getenv("CTRADER_ACCOUNT_ID", "4249105"),
    "CTRADER_INTERNAL_ID":   int(os.getenv("CTRADER_INTERNAL_ID", "47041888")),
    "CTRADER_HOST":          os.getenv("CTRADER_HOST", "demo.ctraderapi.com"),
    "CTRADER_PORT":          int(os.getenv("CTRADER_PORT", "5035")),
}

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bot.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# MT5 CONNECTION
# ─────────────────────────────────────────────
def connect():
    """Initialise MetaTrader 5 connection."""
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    info = mt5.account_info()
    if info is None:
        raise RuntimeError("Unable to fetch MT5 account info.")

    log.info(f"Connected | Account: {info.login} | Balance: {info.balance:.2f}")
    return info


def disconnect():
    mt5.shutdown()
    log.info("MT5 disconnected.")


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
def get_ohlcv(symbol: str, timeframe: int, bars: int = 300) -> pd.DataFrame:
    """Fetch OHLCV data from MT5 and add indicators."""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
    if rates is None or len(rates) == 0:
        raise ValueError(f"No data for {symbol}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df.set_index("time", inplace=True)

    df["ema_fast"] = ta.trend.ema_indicator(df["close"], window=CONFIG["ema_fast"])
    df["ema_slow"] = ta.trend.ema_indicator(df["close"], window=CONFIG["ema_slow"])

    bb = ta.volatility.BollingerBands(
        df["close"],
        window=CONFIG["bb_period"],
        window_dev=CONFIG["bb_std"],
    )
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()

    df["rsi"] = ta.momentum.rsi(df["close"], window=CONFIG["rsi_period"])

    return df.dropna()


# ─────────────────────────────────────────────
# SIGNALS
# ─────────────────────────────────────────────
def ema_signal(df: pd.DataFrame) -> str:
    """EMA crossover signal: 'buy', 'sell', or 'none'."""
    prev = df.iloc[-2]
    curr = df.iloc[-1]

    if prev["ema_fast"] <= prev["ema_slow"] and curr["ema_fast"] > curr["ema_slow"]:
        return "buy"

    if prev["ema_fast"] >= prev["ema_slow"] and curr["ema_fast"] < curr["ema_slow"]:
        return "sell"

    return "none"


def bbands_rsi_signal(df: pd.DataFrame) -> str:
    """Bollinger Bands + RSI mean-reversion signal."""
    row = df.iloc[-1]

    if row["close"] < row["bb_lower"] and row["rsi"] < CONFIG["rsi_oversold"]:
        return "buy"

    if row["close"] > row["bb_upper"] and row["rsi"] > CONFIG["rsi_overbought"]:
        return "sell"

    return "none"


def get_signal(df: pd.DataFrame) -> str:
    strategy = CONFIG["strategy"]

    if strategy == "ema":
        return ema_signal(df)
    if strategy == "bbands":
        return bbands_rsi_signal(df)
    if strategy == "combined":
        s1 = ema_signal(df)
        s2 = bbands_rsi_signal(df)
        if s1 == s2 and s1 != "none":
            log.info(f"Both strategies agree: {s1.upper()}")
            return s1

    return "none"


# ─────────────────────────────────────────────
# RISK MANAGEMENT
# ─────────────────────────────────────────────
def is_trading_session() -> bool:
    hour = datetime.utcnow().hour
    for start, end in CONFIG["trade_sessions"]:
        if start <= hour < end:
            return True
    return False


def daily_loss_breached() -> bool:
    today = datetime.utcnow().date()
    history = mt5.history_deals_get(
        datetime(today.year, today.month, today.day),
        datetime.utcnow(),
    )
    if not history:
        return False

    day_pnl = sum(d.profit for d in history if d.magic == CONFIG["magic_number"])
    limit = CONFIG["account_balance"] * CONFIG["daily_loss_limit"]

    if day_pnl < -limit:
        log.warning(f"Daily loss limit hit: {day_pnl:.2f} < -{limit:.2f}. Pausing.")
        return True
    return False


def count_open_trades(symbol: str) -> int:
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return 0
    return sum(1 for p in positions if p.magic == CONFIG["magic_number"])


def calculate_lot_size(symbol: str, stop_loss_pips: float) -> float:
    info = mt5.account_info()
    balance = float(info.balance)

    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        raise RuntimeError(f"Unable to get symbol info for {symbol}")

    tick_value = float(symbol_info.trade_tick_value)
    tick_size = float(symbol_info.trade_tick_size)
    risk_amount = balance * CONFIG["risk_per_trade"]
    pip_value = tick_value / tick_size if tick_size > 0 else 0.0

    if stop_loss_pips <= 0 or pip_value <= 0:
        return float(symbol_info.volume_min)

    lot = risk_amount / (stop_loss_pips * pip_value)
    lot = max(float(symbol_info.volume_min), lot)
    lot = min(float(symbol_info.volume_max), lot)
    step = float(symbol_info.volume_step)
    lot = round(lot / step) * step

    return max(float(symbol_info.volume_min), round(lot, 2))


# ─────────────────────────────────────────────
# ORDER EXECUTION
# ─────────────────────────────────────────────
def place_order(symbol: str, direction: str, lot: float, sl: float, tp: float):
    order_type = mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log.error("Unable to get current price tick.")
        return False

    price = tick.ask if direction == "buy" else tick.bid

    if CONFIG["paper_mode"]:
        log.info(
            f"[PAPER] {direction.upper()} {lot} lots @ {price:.4f} | SL: {sl:.4f} | TP: {tp:.4f}"
        )
        return True

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       symbol,
        "volume":       lot,
        "type":         order_type,
        "price":        price,
        "sl":           sl,
        "tp":           tp,
        "magic":        CONFIG["magic_number"],
        "comment":      "XAGUSD_BOT",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        error_msg = result.comment if result is not None else "No result returned"
        log.error(f"Order failed: {getattr(result, 'retcode', None)} — {error_msg}")
        return False

    log.info(f"Order placed: {direction.upper()} {lot} lots @ {result.price:.4f}")
    return True


def execute_trade(symbol: str, signal: str, df: pd.DataFrame):
    atr = ta.volatility.average_true_range(
        df["high"], df["low"], df["close"], window=14
    ).iloc[-1]

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log.error("Unable to fetch market tick for execution.")
        return

    price = tick.ask if signal == "buy" else tick.bid
    sl_distance = atr * 1.5
    tp_distance = sl_distance * CONFIG["reward_ratio"]

    if signal == "buy":
        sl = price - sl_distance
        tp = price + tp_distance
    else:
        sl = price + sl_distance
        tp = price - tp_distance

    lot = calculate_lot_size(symbol, sl_distance)
    log.info(
        f"Signal: {signal.upper()} | Price: {price:.4f} | SL: {sl:.4f} | TP: {tp:.4f} | Lots: {lot}"
    )
    place_order(symbol, signal, lot, sl, tp)


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def run_bot():
    connect()
    symbol = CONFIG["symbol"]
    log.info(
        f"Bot started | Symbol: {symbol} | Strategy: {CONFIG['strategy']} | Paper: {CONFIG['paper_mode']}"
    )

    try:
        while True:
            if not is_trading_session():
                log.info("Outside trading hours. Waiting...")
                time.sleep(300)
                continue

            if daily_loss_breached():
                log.info("Daily loss limit breached. Pausing until tomorrow.")
                time.sleep(3600)
                continue

            if count_open_trades(symbol) >= CONFIG["max_open_trades"]:
                log.info(f"Max open trades ({CONFIG['max_open_trades']}) reached. Waiting...")
                time.sleep(60)
                continue

            try:
                df = get_ohlcv(symbol, CONFIG["ema_timeframe"])
                signal = get_signal(df)
            except Exception as e:
                log.error(f"Data error: {e}")
                time.sleep(60)
                continue

            if signal != "none":
                execute_trade(symbol, signal, df)
            else:
                log.info("No signal. Waiting for next candle...")

            time.sleep(60)

    except KeyboardInterrupt:
        log.info("Bot stopped by user.")
    finally:
        disconnect()


# ─────────────────────────────────────────────
# BACKTESTER
# ─────────────────────────────────────────────
class Backtester:
    def __init__(self, symbol: str, timeframe: int, bars: int = 5000):
        self.symbol = symbol
        self.timeframe = timeframe
        self.bars = bars
        self.balance = CONFIG["account_balance"]
        self.trades = []

    def run(self):
        connect()
        df = get_ohlcv(self.symbol, self.timeframe, self.bars)
        disconnect()

        log.info(f"Backtesting on {len(df)} bars...")

        for i in range(52, len(df)):
            window = df.iloc[:i]
            signal = get_signal(window)
            if signal == "none":
                continue

            entry = window["close"].iloc[-1]
            atr = ta.volatility.average_true_range(
                window["high"], window["low"], window["close"], window=14
            ).iloc[-1]

            sl_dist = atr * 1.5
            tp_dist = sl_dist * CONFIG["reward_ratio"]
            sl = entry - sl_dist if signal == "buy" else entry + sl_dist
            tp = entry + tp_dist if signal == "buy" else entry - tp_dist

            future = df.iloc[i:i+20]
            outcome = self._simulate(signal, entry, sl, tp, future)
            self.trades.append(outcome)

        self._report()

    def _simulate(self, direction, entry, sl, tp, future):
        for _, row in future.iterrows():
            if direction == "buy":
                if row["low"] <= sl:
                    return {"result": "loss", "pnl": -(entry - sl)}
                if row["high"] >= tp:
                    return {"result": "win", "pnl": tp - entry}
            else:
                if row["high"] >= sl:
                    return {"result": "loss", "pnl": -(sl - entry)}
                if row["low"] <= tp:
                    return {"result": "win", "pnl": entry - tp}

        return {"result": "timeout", "pnl": -0.0002}

    def _report(self):
        if not self.trades:
            log.info("No trades generated.")
            return

        wins = [t for t in self.trades if t["result"] == "win"]
        losses = [t for t in self.trades if t["result"] == "loss"]
        total = len(self.trades)
        win_pct = len(wins) / total * 100
        total_pnl = sum(t["pnl"] for t in self.trades)
        avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
        avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0

        print("\n" + "═" * 45)
        print("         BACKTEST RESULTS — XAGUSD")
        print("═" * 45)
        print(f"  Total trades  : {total}")
        print(f"  Win rate      : {win_pct:.1f}%")
        print(f"  Avg win       : {avg_win:.4f}")
        print(f"  Avg loss      : {avg_loss:.4f}")
        print(f"  Total P&L     : {total_pnl:.4f} (raw points)")
        print("═" * 45 + "\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XAGUSD Trading Bot")
    parser.add_argument("--backtest", action="store_true", help="Run backtest instead of live")
    parser.add_argument("--live", action="store_true", help="Enable live trading (disables paper mode)")
    args = parser.parse_args()

    if args.live:
        confirm = input("⚠️  LIVE mode enabled. Real money at risk. Type YES to confirm: ")
        if confirm.strip() != "YES":
            print("Aborted.")
            exit(1)
        CONFIG["paper_mode"] = False

    if args.backtest:
        bt = Backtester(CONFIG["symbol"], CONFIG["ema_timeframe"])
        bt.run()
    else:
        run_bot()
