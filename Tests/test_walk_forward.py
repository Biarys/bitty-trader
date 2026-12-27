"""
Checks the walk-forward test. The expected results come from ordinary backtests on prices cut by
hand, with the indicators calculated beforehand on the whole history. TestMultiCharts compares the
periods with a walk-forward made in MultiCharts, see TESTS.md.

Run from the repo root:
    python -m unittest Tests.test_walk_forward
"""
import itertools
import logging
import os
import sys
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.append(sys.path[0] + "/..")
import Backtest.platform_core as bt
from Backtest import constants as C
from Backtest.data_reader import ReaderFactory
from Backtest.settings import Settings
from Backtest.walk_forward import make_windows, walk_forward
from Tests import test_portfolio_accounting as accounting
from Tests import test_multicharts as multicharts
from Tests.test_universe import TopMomentum

AT_OPEN = Settings(**accounting.NEXT_OPEN_FILLS, pct_invest=0.3, commission_per_share=0.01, slippage=0.02)
AT_CLOSE = Settings(pct_invest=0.3, commission_min=1)
OPEN_TO_CLOSE = Settings(buy_on="Open", buy_delay=1, short_on="Open", short_delay=1, pct_invest=0.3)
GRID = {"fast": [5, 10], "slow": [25, 40]}
MONEY = [C.ENTRY_PRICE, C.EXIT_PRICE, C.WEIGHT, C.DOLLAR_PROFIT, C.FEES]


def load(names=("AAPL", "DDD", "DY")):
    """Prices with every average and the ATR as columns, so a cut of them needs no history."""
    reader = ReaderFactory("csv_files", accounting.data_path())
    frames = {}
    for name in names:
        prices = reader.read_data(f"{name}.csv")[1]
        for period in (5, 10, 25, 40):
            prices[f"SMA{period}"] = prices[C.CLOSE].rolling(period).mean().round(4)
        prices["Range"] = (prices[C.HIGH] - prices[C.LOW]).rolling(10).mean()
        frames[name] = prices
    return frames


class Cross(bt.Backtest):
    fast, slow = 5, 25
    stop = 0

    def logic(self, data, cond):
        cond.buy = data[f"SMA{self.fast}"] > data[f"SMA{self.slow}"]
        cond.short = data[f"SMA{self.fast}"] < data[f"SMA{self.slow}"]
        if self.stop:
            for side in (C.BUY, C.SHORT):
                cond.apply_stop(side, data, self.stop * data["Range"], trail=True)


class CrossWithStop(Cross):
    stop = 5


class RealAverages(bt.Backtest):
    """The same as Cross, with averages calculated in logic, so they need the history."""
    fast, slow = 5, 25

    def logic(self, data, cond):
        fast, slow = (data[C.CLOSE].rolling(period).mean().round(4) for period in (self.fast, self.slow))
        cond.buy, cond.short = fast > slow, fast < slow


class Never(bt.Backtest):
    fast = 5

    def logic(self, data, cond):
        cond.buy = cond.sell = data[C.CLOSE] < 0
        cond.sell = cond.sell.copy()


def backtest(strategy, frames, settings, values=None, **arguments):
    run = strategy("x", settings=settings)
    for name, value in (values or {}).items():
        setattr(run, name, value)
    return run.run(ReaderFactory("at", frames), **arguments)


def between(frames, start, end):
    cut = {name: frame[(frame.index >= start) & (frame.index < end)] for name, frame in frames.items()}
    return {name: frame for name, frame in cut.items() if len(frame)}


def rows(trades):
    trades = trades[trades[C.WEIGHT] > 0].copy()
    trades[C.DATE_EXIT] = trades[C.DATE_EXIT].astype(str).str[:10]
    return trades.sort_values([C.DATE_ENTRY, C.SYMBOL])[
        [C.SYMBOL, C.DIRECTION, C.DATE_ENTRY, C.DATE_EXIT, *MONEY]].reset_index(drop=True)


class TestTradingWindow(unittest.TestCase):
    """Backtest.run with start and close_at_end."""
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)
        cls.frames = load()
        cls.start, cls.end = pd.Timestamp("2013-01-01"), pd.Timestamp("2015-01-01")
        cls.history = {name: frame[frame.index < cls.end] for name, frame in cls.frames.items()}
        cls.cut = between(cls.frames, cls.start, cls.end)

    def cases(self):
        for strategy in (Cross, CrossWithStop):
            for name, settings in (("open", AT_OPEN), ("close", AT_CLOSE), ("open to close", OPEN_TO_CLOSE)):
                yield self.subTest(strategy=strategy.__name__, fills=name), strategy, settings

    def test_start_gives_the_same_as_cutting_the_prices(self):
        for test, strategy, settings in self.cases():
            with test:
                ours = backtest(strategy, self.history, settings, start=self.start)
                expected = backtest(strategy, self.cut, settings)
                self.assertGreater(len(expected.trade_list), 20)
                pd.testing.assert_frame_equal(ours.trade_list, expected.trade_list)
                pd.testing.assert_series_equal(ours.portfolio.equity_curve, expected.portfolio.equity_curve)
                pd.testing.assert_frame_equal(ours.statistics.summary, expected.statistics.summary)

    def test_indicators_see_the_bars_before_start(self):
        ours = backtest(RealAverages, self.history, AT_OPEN, start=self.start)
        pd.testing.assert_frame_equal(ours.trade_list, backtest(Cross, self.cut, AT_OPEN).trade_list)

    def test_close_at_end(self):
        for test, strategy, settings in self.cases():
            with test:
                left_open = backtest(strategy, self.cut, settings)
                closed = backtest(strategy, self.cut, settings, close_at_end=True)
                last = self.cut["AAPL"].index[-1]
                self.assertFalse((closed.trade_list[C.DATE_EXIT] == "Open").any())
                self.assertTrue((closed.portfolio.weights[-1] == 0).all())
                # the account ends with cash only, and the trades add up to it
                self.assertAlmostEqual(closed.portfolio.value[-1], closed.portfolio.avail_amount[-1])
                self.assertAlmostEqual(closed.portfolio.value[-1] - settings.start_amount,
                                       closed.trade_list[C.DOLLAR_PROFIT][closed.trade_list[C.WEIGHT] > 0].sum())
                expected, ours = rows(left_open.trade_list), rows(closed.trade_list)
                expected = expected[expected[C.DATE_ENTRY] < last].reset_index(drop=True)
                still_open = expected[C.DATE_EXIT] == "Open"
                self.assertTrue(still_open.any())
                pd.testing.assert_frame_equal(ours[~still_open], expected[~still_open])
                # the ones left open now sell at the last close, slippage included
                for _, trade in ours[still_open].iterrows():
                    side = 1 if trade[C.DIRECTION] == C.LONG else -1
                    self.assertEqual(trade[C.DATE_EXIT], f"{last:%Y-%m-%d}")
                    self.assertAlmostEqual(trade[C.EXIT_PRICE],
                                           self.cut[trade[C.SYMBOL]][C.CLOSE].iloc[-1] - side * settings.slippage)

    def test_a_reversal_on_the_last_bar_only_closes(self):
        dates = pd.bdate_range("2020-01-01", periods=6, name=C.DATE)
        price = pd.Series([10.0, 11, 12, 13, 14, 15], index=dates)
        frame = pd.DataFrame({C.OPEN: price - 0.5, C.HIGH: price + 1, C.LOW: price - 1, C.CLOSE: price, C.VOLUME: 1})
        frame["SMA5"], frame["SMA25"] = [1, 1, 1, 1, 1, -1], 0
        trades = backtest(Cross, {"A": frame}, Settings(), close_at_end=True).trade_list
        self.assertEqual(trades[C.DIRECTION].tolist(), [C.LONG])
        self.assertEqual(trades[C.EXIT_PRICE].tolist(), [15])


class TestWalkForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.CRITICAL)
        cls.addClassCleanup(logging.disable, logging.NOTSET)
        cls.frames = load()
        cls.reader = ReaderFactory("at", cls.frames)

    def by_hand(self, strategy, settings, windows, sort_by):
        """The same test from ordinary backtests: chosen values, trades and equity of each window."""
        equity, chosen, trades, curves = settings.start_amount, [], [], []
        for train_start, test_start, test_end in windows:
            scores = {}
            for fast in GRID["fast"]:
                for slow in GRID["slow"]:
                    result = backtest(strategy, between(self.frames, train_start, test_start), settings,
                                      {"fast": fast, "slow": slow}, close_at_end=True)
                    scores[fast, slow] = result.statistics.summary.loc[sort_by, "All"]
            fast, slow = max(scores, key=scores.get)
            chosen.append((fast, slow))
            result = backtest(strategy, between(self.frames, test_start, test_end),
                              replace(settings, start_amount=equity), {"fast": fast, "slow": slow}, close_at_end=True)
            equity = result.portfolio.value[-1]
            trades.append(result.trade_list)
            curves.append(result.portfolio.equity_curve)
        return chosen, pd.concat(trades), pd.concat(curves)

    def check_by_hand(self, strategy, settings, sort_by, anchored):
        ours = walk_forward(strategy, self.reader, GRID, 24, 9, settings, sort_by, anchored)
        chosen, trades, equity = self.by_hand(strategy, settings, make_windows(self.frames, 24, 9, anchored), sort_by)
        self.assertEqual(list(zip(ours.windows["fast"], ours.windows["slow"])), chosen)
        pd.testing.assert_frame_equal(rows(ours.result.trade_list), rows(trades))
        pd.testing.assert_series_equal(ours.result.portfolio.equity_curve, equity)
        self.assertTrue(equity.index.is_monotonic_increasing and equity.index.is_unique)
        return chosen

    def test_same_as_by_hand(self):
        # not the same values every time, or choosing them wouldn't be checked
        self.assertGreater(len(set(self.check_by_hand(Cross, AT_OPEN, "Net profit", False))), 1)

    def test_same_as_by_hand_anchored_with_stops(self):
        self.check_by_hand(CrossWithStop, AT_CLOSE, "Sharpe", True)

    def test_the_joined_result_adds_up(self):
        ours = walk_forward(RealAverages, self.reader, GRID, 24, 6, AT_OPEN)
        result, summary = ours.result, ours.result.statistics.summary["All"]
        self.assertAlmostEqual(summary["Final equity"], AT_OPEN.start_amount + summary["Net profit"])
        self.assertAlmostEqual(result.trade_list[C.PORTFOLIO_VALUE].iloc[-1], summary["Final equity"])
        self.assertAlmostEqual(result.portfolio.fees.sum(), summary["Fees"])
        self.assertAlmostEqual((1 + ours.windows["Test Total return"]).prod(), 1 + summary["Total return"])
        # every bar after the first training period is traded once
        dates = self.frames["AAPL"].index
        self.assertTrue(result.portfolio.close.index.equals(dates[dates >= ours.windows["Test start"][0]]))
        self.assertEqual(len(ours.training), 4 * len(ours.windows))
        best = ours.training.groupby("Window")["Net profit"].max()
        np.testing.assert_allclose(ours.windows["Train Net profit"], best)

    def test_later_prices_change_nothing_before_them(self):
        whole = walk_forward(RealAverages, self.reader, GRID, 24, 6, AT_OPEN)
        cut = whole.windows["Test end"][1] + pd.Timedelta(days=1)
        part = walk_forward(RealAverages, ReaderFactory("at", between(self.frames, pd.Timestamp(0), cut)), GRID, 24, 6, AT_OPEN)
        self.assertEqual(len(part.windows), 2)
        pd.testing.assert_frame_equal(part.windows, whole.windows.iloc[:2])
        equity = whole.result.portfolio.equity_curve
        pd.testing.assert_series_equal(part.result.portfolio.equity_curve, equity[equity.index < cut])

    def test_workers_and_settings_as_params(self):
        grid = {"fast": [5, 10], "pct_invest": [0.1, 0.3]}
        calls = []
        one = walk_forward(Cross, self.reader, grid, 24, 12, AT_OPEN, "Sharpe")
        many = walk_forward(Cross, self.reader, grid, 24, 12, AT_OPEN, "Sharpe", workers=2,
                            progress=lambda *call: calls.append(call))
        pd.testing.assert_frame_equal(one.windows, many.windows)
        pd.testing.assert_frame_equal(one.training, many.training)
        pd.testing.assert_frame_equal(one.result.trade_list, many.result.trade_list)
        total = 5 * len(one.windows)
        self.assertEqual(calls, [(done, total) for done in range(total + 1)])

    def test_an_asset_that_starts_later_or_ends_earlier(self):
        frames = dict(self.frames)
        frames["DDD"] = frames["DDD"][frames["DDD"].index >= "2014-02-03"]
        frames["DY"] = frames["DY"][frames["DY"].index < "2013-05-15"]
        result = walk_forward(RealAverages, ReaderFactory("at", frames), GRID, 24, 6, AT_OPEN).result
        trades = result.trade_list[result.trade_list[C.WEIGHT] > 0]
        self.assertEqual(set(trades[C.SYMBOL]), {"AAPL", "DDD", "DY"})
        self.assertGreaterEqual(trades[C.DATE_ENTRY][trades[C.SYMBOL] == "DDD"].min(), pd.Timestamp("2014-02-03"))
        self.assertLess(trades[C.DATE_ENTRY][trades[C.SYMBOL] == "DY"].max(), pd.Timestamp("2013-05-15"))
        self.assertAlmostEqual(result.portfolio.value[-1], AT_OPEN.start_amount + trades[C.DOLLAR_PROFIT].sum())
        self.assertTrue(np.isfinite(result.statistics.benchmark).all())

    def test_universe(self):
        reader = ReaderFactory("csv_files", accounting.data_path())
        grid, settings = {"pct_invest": [0.2, 0.4]}, Settings(**accounting.NEXT_OPEN_FILLS)
        scored = walk_forward(TopMomentum, reader, grid, 120, 60, settings)
        members = TopMomentum("x").run(reader).universe
        self.assertTrue((scored.result.universe.sum(axis=1) <= 2).all())
        given = walk_forward(TopMomentum, reader, grid, 120, 60, settings, universe=members)
        pd.testing.assert_frame_equal(scored.windows, given.windows)
        pd.testing.assert_frame_equal(scored.result.trade_list, given.result.trade_list)

    def test_unknown_statistics_and_no_trades(self):
        ours = walk_forward(Never, self.reader, {"fast": [5, 10]}, 24, 12, sort_by="Win rate")
        self.assertTrue((ours.windows["fast"] == 5).all())
        self.assertEqual(len(ours.result.trade_list), 0)
        self.assertTrue((ours.result.portfolio.equity_curve == 10000).all())

    def test_the_best_is_the_lowest_for_some_statistics(self):
        for name, lowest in (("Fees", True), ("Longest drawdown days", True), ("Max drawdown pct", False), ("Calmar", False)):
            with self.subTest(name):
                ours = walk_forward(Cross, self.reader, GRID, 60, 24, AT_OPEN, sort_by=name)
                values = ours.training.groupby("Window")[name]
                expected = values.min() if lowest else values.max()
                self.assertTrue((values.min() < values.max()).any())
                np.testing.assert_allclose(ours.windows[f"Train {name}"], expected)

    def test_stops_when_asked(self):
        self.assertIsNone(walk_forward(Cross, self.reader, GRID, 24, 12, should_stop=lambda: True))

    def test_windows(self):
        frames = {"A": pd.DataFrame(index=pd.bdate_range("2020-01-01", "2022-02-15"))}
        dates = lambda anchored: [tuple(f"{date:%Y-%m-%d}" for date in window)
                                  for window in make_windows(frames, 12, 6, anchored)]
        self.assertEqual(dates(False), [("2020-01-01", "2021-01-01", "2021-07-01"), ("2020-07-01", "2021-07-01", "2022-01-01"),
                                        ("2021-01-01", "2022-01-01", "2022-07-01")])
        self.assertEqual({window[0] for window in dates(True)}, {"2020-01-01"})
        self.assertEqual([window[1:] for window in dates(True)], [window[1:] for window in dates(False)])

    def test_bad_input_is_refused(self):
        for arguments in (({"fast": [5]}, 0, 6), ({"fast": [5]}, 24, 1.5), ({"fast": [5]}, 600, 6), ({"fast": []}, 24, 6),
                          ({"nope": [5]}, 24, 6), ({"start_amount": [5]}, 24, 6), ({"fast": [5]}, 24, 6, None, "nope")):
            with self.subTest(arguments), self.assertRaises(ValueError):
                walk_forward(Cross, self.reader, *arguments)


class TestMultiCharts(unittest.TestCase):
    """
    Run 20: AAPL, SMA 5, 10, 15 against 20, 25, 30, 2520 bars of training and 1260 of testing.
    MultiCharts leaves out the trade still open at the end of a period, and its script needs SlowLen
    bars of a period before its first signal. Ours has neither, so both are done by hand here.
    """
    def test_periods_and_choices_match(self):
        exported = pd.read_csv(os.path.join(multicharts.FOLDER, "trades", "walk_forward_AAPL.csv"),
                               parse_dates=["IS start", "IS end", "OOS start", "OOS end"])
        self.prices = multicharts.load_prices("AAPL")
        self.settings = Settings(**multicharts.AT_NEXT_OPEN, **multicharts.TEN_SHARES)
        self.assertEqual(len(exported), 6)
        for _, window in exported.iterrows():
            with self.subTest(start=window["IS start"]):
                chosen = window["FastLen"], window["SlowLen"]
                trained = {pair: self.profits(window["IS start"], window["IS end"], *pair)
                           for pair in itertools.product((5, 10, 15), (20, 25, 30))}
                self.assertEqual(max(trained, key=lambda pair: trained[pair].sum()), chosen)
                self.compare(trained[chosen], window, "IS")
                self.compare(self.profits(window["OOS start"], window["OOS end"], *chosen), window, "OOS")

    def profits(self, start, end, fast, slow):
        prices = self.prices[start:end]
        strategy = type("Cross", (multicharts.Cross,), {"fast": fast, "slow": slow})
        trades = strategy("x", settings=self.settings).run(
            ReaderFactory("at", {"AAPL": prices}), start=prices.index[min(slow, len(prices)) - 1], close_at_end=True).trade_list
        still_open = (pd.to_datetime(trades[C.DATE_EXIT]) == prices.index[-1]) & (trades[C.EXIT_PRICE] == prices[C.CLOSE].iloc[-1])
        return trades[C.DOLLAR_PROFIT][~still_open].astype(float).round(6)

    def compare(self, profits, window, period):
        ours = {"Net Profit": profits.sum(), "Gross Profit": profits[profits > 0].sum(),
                "Gross Loss": profits[profits < 0].sum(), "Total Trades": len(profits),
                "Winning Trades": (profits > 0).sum(), "Losing Trades": (profits < 0).sum()}
        for name, value in ours.items():
            self.assertAlmostEqual(value, window[f"{period} {name}"], places=4, msg=f"{period} {name}")


if __name__ == "__main__":
    unittest.main()
