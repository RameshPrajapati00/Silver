# Silver

## XAGUSD Trading Bot

A Python trading bot for MetaTrader 5 that combines two strategies:

- EMA crossover trend following
- Bollinger Band + RSI mean reversion

Risk management includes:

- 1.5% maximum risk per trade
- 1:2 risk:reward ratio
- Daily loss limit of 5%
- Maximum 3 concurrent trades

## Requirements

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root or use the provided `.env.example` file. The bot loads cTrader configuration from environment variables using `python-dotenv`.

```bash
cp .env.example .env
```

## Usage

Run live trading in paper mode (default):

```bash
python bot.py
```

Run the backtester on historical MT5 data:

```bash
python bot.py --backtest
```

Enable live mode to place real orders (use with caution):

```bash
python bot.py --live
```

> Live mode requires typing `YES` to confirm before real orders are sent.
