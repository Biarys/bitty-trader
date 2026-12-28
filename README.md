# Bitty Trader

A backtesting platform for stock strategies, written in Python. You describe a strategy as a small
class, and Bitty Trader runs it over a whole portfolio, from Python or from a local web page.

- **Portfolio backtests**: long and short, position sizing, margin, commissions, slippage and spread
- **Orders**: fixed and trailing stops, profit targets, entry and exit delays
- **Universe selection and ranking**: choose which stocks can trade on each date, and which get the cash first
- **Results**: trade list, equity curve, drawdown and statistics, next to a buy-and-hold benchmark
- **Optimization**: grid search and walk-forward testing
- **Web page**: charts with trades and indicators, live preview while you edit a strategy, and run comparison
- **Checked against other software**: tests compare the trades with results from AmiBroker and MultiCharts

## Install

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Biarys/bitty-trader.git
cd bitty-trader
uv sync
```

Run every command below from this folder.

## Run the web page

```bash
uv run flask --app Middleware run
```

Open http://127.0.0.1:5000/chart, pick a strategy and press **Run**. Sample prices for six stocks are included, and
you can choose another folder on the page. The page loads its chart libraries from the internet.

The web app is meant for one user on their own computer. Don't expose it to the internet.

## Run a backtest from Python

Save this as `my_backtest.py` in the project folder:

```python
from Backtest.data_reader import ReaderFactory
from Backtest.settings import Settings
from main import StrategySMALong

if __name__ == "__main__":
    # signals use the close, so buy and sell at the next day's open
    settings = Settings(buy_on="Open", buy_delay=1, sell_on="Open", sell_delay=1)
    reader = ReaderFactory("csv_files", "Tests/MultiCharts/data")

    result = StrategySMALong("My run", settings=settings).run(reader)
    print(result.trade_list)
    print(result.statistics)
```

```bash
uv run python my_backtest.py
```

All options, such as starting cash, position size and costs, are in [Backtest/settings.py](Backtest/settings.py).

## Write a strategy

Subclass `Backtest` and set the conditions in `logic`. Each one is a True/False pandas Series over all dates:

```python
import Backtest.platform_core as bt
from Backtest.indicators import SMA


class SMACross(bt.Backtest):
    fast = 5
    slow = 25

    def logic(self, current_asset, cond):
        fast = SMA(current_asset, "Close", self.fast)()
        slow = SMA(current_asset, "Close", self.slow)()

        cond.buy = fast > slow
        cond.sell = fast < slow
        # for short trades, set cond.short and cond.cover

        cond.plot("SMA fast", fast, color="orange")  # drawn on the web page
```

[TA-Lib](https://ta-lib.org/) indicators work too. See `StrategyRSI` in [main.py](main.py).

To use a strategy on the web page, add it to `BT_STRATEGIES` in [Middleware/routes.py](Middleware/routes.py) as
`"Name": "module:Class"`, then restart the server.

### Optimize it

Values set on the class, such as `fast`, and most settings can be optimized. Add this inside the
`if __name__ == "__main__":` block above:

```python
    from Backtest.optimizer import optimize

    table = optimize(StrategySMALong, reader, {"fast": [5, 10], "slow": [25, 50]}, settings=settings)
    print(table)  # one row per combination, best first
```

For walk-forward testing, see [Backtest/walk_forward.py](Backtest/walk_forward.py).

## Use your own data

Put one CSV file per stock in a folder, named after its symbol, such as `AAPL.csv`. The columns `Date`, `Open`,
`High`, `Low` and `Close` are required and must be spelled exactly like this. `Volume` is optional.

Pass the folder to `ReaderFactory("csv_files", "path/to/folder")`, or choose it on the web page.

## Run the tests

```bash
uv run python -m unittest Tests.test_refactored_integration -v
uv run python -m unittest Tests.test_api Tests.test_runs Tests.test_preview Tests.test_optimizations
```

The browser tests need Chromium, installed once:

```bash
uv run playwright install chromium
uv run python -m unittest Tests.test_chart_page
```

## Project layout

| Folder | What it holds |
|---|---|
| [Backtest](Backtest) | The backtester: signals, portfolio, statistics, optimizer |
| [Middleware](Middleware) | The web page and its API |
| [auto_trading](auto_trading) | Live trading with Interactive Brokers |
| [Tests](Tests) | Tests, sample prices and reference trades |
| [main.py](main.py) | Sample strategies |

## Status and limits

- **Live trading doesn't work at the moment.** The Interactive Brokers module hasn't been updated to the current
  backtester.
- Cases where backtest results can mislead are listed in [CAVEATS.md](CAVEATS.md).
- Planned work is in [TODO.md](TODO.md).

Backtest results don't predict future returns. This project is not financial advice.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Your first pull request needs your agreement to a short
[contributor license agreement](CLA.md).

## License

Bitty Trader is source-available under the Apache License 2.0 with the Commons Clause. See [LICENSE](LICENSE).

You may use and change it for free, including to trade your own money or your fund's. You may not sell it, or
offer a paid product or hosted service whose value comes entirely or substantially from it.

For a commercial license, [open an issue](https://github.com/Biarys/bitty-trader/issues).
