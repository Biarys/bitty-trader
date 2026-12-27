"""
Walk-forward test: are the parameters an optimization picks still good on prices it hasn't seen?

The prices are split into windows. In each one the parameters are optimized on a training period and
the best ones then trade the test period right after it. The next window starts one test period
later. The test periods follow each other without gaps, so together they are one backtest in which
every trade was made with parameters chosen beforehand.

    |---- train ----|- test -|
             |---- train ----|- test -|
                      |---- train ----|- test -|
"""
import logging
from dataclasses import dataclass, replace
from datetime import datetime

import pandas as pd

from Backtest.optimizer import _check_params, grid_combinations, run_tasks, run_window
from Backtest.portfolio import Portfolio
from Backtest.results import BacktestResult
from Backtest.settings import Settings
from Backtest.statistics import LOWEST_IS_BEST, UNITS
from Backtest import constants as C

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WalkForwardResult:
    """
    - windows:  a row per window: Train start, Train end, Test start, Test end (the last days
                included), the chosen parameters, then "Train ..." and "Test ..." with the
                statistic they were chosen by, the CAGR and the total return
    - training: a row per window and combination: Window (the row in windows), the parameters and
                the statistics of the training period
    - result:   the test periods joined into one BacktestResult
    """
    windows: pd.DataFrame
    training: pd.DataFrame
    result: BacktestResult


def walk_forward(strategy, reader, params, train_months, test_months, settings=None, sort_by="Net profit",
                 anchored=False, workers=None, universe=None, should_stop=lambda: False,
                 progress=lambda finished, total: None):
    """
    Inputs:
        - strategy, reader, params, settings, workers, universe: as for optimize
        - train_months, test_months: length of the training and test periods
        - sort_by: the statistic that picks the best combination: the highest, or the lowest for those in
                   statistics.LOWEST_IS_BEST
        - anchored: True starts every training period at the first bar, so they get longer.
                    False moves the start along, so they all have the same length
        - should_stop: asked between runs. Once it is true, walk_forward returns None
        - progress: called with the runs finished and their total

    Each period starts without positions and closes what it still holds at its last close, with
    costs. A test period starts with the money the one before ended with. Indicators can use the
    prices before a period. If the chosen statistic is unknown for every combination, such as a Sharpe
    ratio without trades, the parameters of the window before are kept.

    Returns a WalkForwardResult. The last test period can be shorter than the others.
    """
    settings = Settings() if settings is None else settings
    _check_params(strategy, params)
    if sort_by not in UNITS:
        raise ValueError(f"sort_by must be one of {sorted(UNITS)}, got {sort_by!r}")
    if "start_amount" in params:
        raise ValueError("start_amount can't be optimized, each test period starts with what the last one ended with")
    if universe is not None and "universe_size" in params:
        raise ValueError("a given universe doesn't change with universe_size, leave one of them out.")
    frames = dict(reader.read_data(key) for key in reader.keys)
    frames = {name: frame for name, frame in frames.items() if len(frame)}
    windows = make_windows(frames, train_months, test_months, anchored)
    combinations = grid_combinations(params)
    logger.info(f"Walk-forward of {strategy.__name__}: {len(windows)} windows, {len(combinations)} combinations.")

    # the training periods don't depend on each other, so they all run at once
    tasks = [(strategy, settings, combination, (train_start, test_start))
             for train_start, test_start, _ in windows for combination in combinations]
    total = len(tasks) + len(windows)
    progress(0, total)
    summaries = [None] * len(tasks)
    for finished, (i, summary, error) in enumerate(run_tasks(tasks, frames, workers, universe, should_stop), 1):
        if error is not None:
            raise error
        summaries[i] = summary
        progress(finished, total)
    if None in summaries:
        return None

    size, rows, results, best = len(combinations), [], [], 0
    equity = settings.start_amount
    for k, (train_start, test_start, test_end) in enumerate(windows):
        if should_stop():
            return None
        trained = pd.DataFrame(summaries[k * size:(k + 1) * size])
        if trained[sort_by].notna().any():
            # the first one if several are equal
            best = trained[sort_by].idxmin() if sort_by in LOWEST_IS_BEST else trained[sort_by].idxmax()
        else:
            logger.warning(f"{sort_by} is unknown for every combination from {train_start:%Y-%m-%d}, "
                           f"so {combinations[best]} is used.")
        result = run_window(strategy, frames, replace(settings, start_amount=equity), combinations[best],
                            test_start, test_end, universe)
        results.append(result)
        tested = result.statistics.summary["All"]
        dates = result.portfolio.close.index
        rows.append({"Train start": train_start, "Train end": _last_date(frames, test_start),
                     "Test start": dates[0], "Test end": dates[-1], **combinations[best],
                     **{f"{period} {name}": values[name] for name in dict.fromkeys((sort_by, "CAGR", "Total return"))
                        for period, values in (("Train", trained.loc[best]), ("Test", tested))}})
        progress(len(tasks) + k + 1, total)
        equity = float(tested["Final equity"])
        if equity <= 0:
            logger.warning(f"The account ran out by {dates[-1]:%Y-%m-%d}, so the later windows are left out.")
            break

    training = pd.concat([pd.DataFrame({"Window": [k for k in range(len(windows)) for _ in combinations]}),
                          pd.DataFrame(combinations * len(windows)), pd.DataFrame(summaries)], axis=1)
    return WalkForwardResult(pd.DataFrame(rows), training, _join(results, strategy.__name__, settings))


def make_windows(frames, train_months, test_months, anchored=False):
    """[(train start, test start, test end)], each period ending just before the next date."""
    for name, months in (("train_months", train_months), ("test_months", test_months)):
        if not isinstance(months, int) or isinstance(months, bool) or months < 1:
            raise ValueError(f"{name} must be a whole number of months, 1 or more, got {months!r}")
    if not frames:
        raise ValueError("there are no prices")
    first = min(frame.index[0] for frame in frames.values()).normalize()
    last = max(frame.index[-1] for frame in frames.values())

    def after(months):
        return first + pd.DateOffset(months=months)

    windows = []
    while after(train_months + len(windows) * test_months) <= last:
        moved = len(windows) * test_months
        window = (first if anchored else after(moved), after(moved + train_months),
                  after(moved + train_months + test_months))
        for start, end in (window[:2], window[1:]):
            if not any(((frame.index >= start) & (frame.index < end)).any() for frame in frames.values()):
                raise ValueError(f"there are no prices from {start:%Y-%m-%d} until {end:%Y-%m-%d}")
        windows.append(window)
    if not windows:
        raise ValueError(f"the prices go from {first:%Y-%m-%d} to {last:%Y-%m-%d}, which leaves nothing to test "
                         f"after {train_months} months of training")
    return windows


def _last_date(frames, end):
    """The last bar before end."""
    dates = (frame.index[frame.index < end] for frame in frames.values())
    return max(before[-1] for before in dates if len(before))


def _join(results, name, settings):
    """One BacktestResult of runs that follow each other, each starting with the equity of the last."""
    # an asset without prices in a window has no column there. 0 is a close that isn't known yet
    close = pd.concat([result.portfolio.close for result in results])
    close = close.where(close > 0)
    keys = list(close.columns)
    portfolio = Portfolio(close, pd.Index(close.index, dtype=object), keys, settings)

    def joined(field):
        frames = [pd.DataFrame(getattr(result.portfolio, field), columns=result.portfolio.keys) for result in results]
        return pd.concat(frames)[keys].fillna(0).to_numpy(dtype=float)

    portfolio.weights, portfolio.entry_shares = joined("weights"), joined("entry_shares")
    for field in ("value", "avail_amount", "fees"):
        setattr(portfolio, field, pd.concat([pd.Series(getattr(result.portfolio, field)) for result in results]).to_numpy())
    portfolio._generate_equity_curve()

    trades = pd.concat([result.trade_list for result in results], ignore_index=True)
    trades[C.CUM_PROFIT] = trades[C.DOLLAR_PROFIT].cumsum()
    trades[C.PORTFOLIO_VALUE] = trades[C.CUM_PROFIT] + settings.start_amount

    universe = None
    if results[0].universe is not None:
        parts = [result.universe.reindex(result.portfolio.close.index) for result in results]
        universe = pd.concat(parts).astype("boolean").fillna(False).astype(bool)
    return BacktestResult(name, settings, trades, portfolio, datetime.now(), universe)
