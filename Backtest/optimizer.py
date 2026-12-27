import itertools
import logging
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import fields, replace

import pandas as pd

from Backtest.data_reader import ReaderFactory
from Backtest.settings import Settings
from Backtest.statistics import LOWEST_IS_BEST

logger = logging.getLogger(__name__)

_SETTINGS_FIELDS = {f.name for f in fields(Settings)}
# prices and universe shared by the runs of one worker process
_frames = None
_universe = None


def optimize(strategy, reader, params, settings=None, sort_by="Net profit", workers=None, universe=None):
    """
    Grid search: runs the strategy once for every combination of the parameter values.

    Inputs:
        - strategy: a Backtest subclass
        - reader: a ReaderFactory. The prices are read once and shared by all runs
        - params: dict of name -> list of values. A name is a Settings field or an attribute the
                  strategy class sets, such as `fast = 5`
        - settings: the Settings the parameters change, default Settings()
        - sort_by: statistic of statistics.summary["All"] to sort by, best first: the highest, or the
                   lowest for those in statistics.LOWEST_IS_BEST
        - workers: number of processes. None runs the combinations one after another
        - universe: a ready universe for every run, such as result.universe of one run, so it
                    isn't worked out again for each combination. See Backtest.run

    Returns a DataFrame with one row per combination: the parameter values, then the statistics.
    """
    settings = Settings() if settings is None else settings
    _check_params(strategy, params)
    if universe is not None and "universe_size" in params:
        raise ValueError("a given universe doesn't change with universe_size, leave one of them out.")
    frames = dict(reader.read_data(key) for key in reader.keys)
    combinations = grid_combinations(params)
    logger.info(f"Optimizing {strategy.__name__} over {len(combinations)} combinations.")

    summaries = [None] * len(combinations)
    for i, summary, error in run_grid(strategy, frames, combinations, settings, workers, universe):
        if error is not None:
            raise error
        summaries[i] = summary

    result = pd.concat([pd.DataFrame(combinations), pd.DataFrame(summaries)], axis=1)
    if sort_by is not None:
        result = result.sort_values(sort_by, ascending=sort_by in LOWEST_IS_BEST, kind="stable", ignore_index=True)
    return result


def grid_combinations(params):
    """Every combination of the values in {name: values}, as a list of {name: value}."""
    return [dict(zip(params, values)) for values in itertools.product(*params.values())]


def run_grid(strategy, frames, combinations, settings, workers=None, universe=None, should_stop=lambda: False):
    """
    Runs the combinations and yields (index, summary, error) as each one finishes, in any order
    with workers. summary is None if the combination raised error, and the others go on.
    should_stop is asked between runs, and at least twice a second with workers: once it is true,
    the runs already going are finished without their results, and no more are started.
    frames is {asset name: prices}, the rest is as for optimize.
    """
    tasks = [(strategy, settings, combination, None) for combination in combinations]
    yield from run_tasks(tasks, frames, workers, universe, should_stop)


def run_tasks(tasks, frames, workers=None, universe=None, should_stop=lambda: False):
    """
    run_grid for a list of (strategy, settings, combination, window). window is None for all prices,
    or (start, end), see run_window.
    """
    if not workers:
        _share(frames, universe)
        for i, task in enumerate(tasks):
            if should_stop():
                return
            try:
                summary, error = _run_task(task), None
            except Exception as raised:
                summary, error = None, raised
            yield i, summary, error
        return

    pool = ProcessPoolExecutor(workers, initializer=_share, initargs=(frames, universe))
    try:
        futures = {pool.submit(_run_task, task): i for i, task in enumerate(tasks)}
        pending = set(futures)
        while pending and not should_stop():
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                error = future.exception()
                yield futures[future], None if error else future.result(), error
    finally:
        # also when the caller stops reading the results
        pool.shutdown(cancel_futures=True)


def _check_params(strategy, params):
    for name, values in params.items():
        if name not in _SETTINGS_FIELDS and (not hasattr(strategy, name) or callable(getattr(strategy, name))):
            raise ValueError(f"'{name}' is neither a Settings field nor an attribute of {strategy.__name__}.")
        if not len(values):
            raise ValueError(f"'{name}' has no values.")


def _share(frames, universe=None):
    global _frames, _universe
    _frames, _universe = frames, universe


def _run_task(task):
    strategy, settings, combination, window = task
    if window is None:
        return run_combination(strategy, ReaderFactory("at", _frames), settings, combination, _universe)
    result = run_window(strategy, _frames, settings, combination, *window, _universe)
    return result.statistics.summary["All"].to_dict()


def run_combination(strategy, reader, settings, combination, universe=None):
    """One run with the given parameter values. Returns the 'All' statistics as a dict."""
    return _strategy(strategy, settings, combination).run(reader, universe=universe).statistics.summary["All"].to_dict()


def run_window(strategy, frames, settings, combination, start, end, universe=None):
    """
    One run that trades from start until just before end, and closes its positions on the last bar.
    Indicators see the bars before start. Assets without a bar in the window are left out.
    Returns the BacktestResult.
    """
    cut = {name: frame[frame.index < end] for name, frame in frames.items()}
    cut = {name: frame for name, frame in cut.items() if len(frame) and frame.index[-1] >= start}
    return _strategy(strategy, settings, combination).run(
        ReaderFactory("at", cut), universe=universe, start=start, close_at_end=True)


def _strategy(strategy, settings, combination):
    """The strategy with the given parameter values, ready to run."""
    changed = {k: v for k, v in combination.items() if k in _SETTINGS_FIELDS}
    name = ", ".join(f"{k}={v}" for k, v in combination.items())
    run = strategy(name, settings=replace(settings, **changed))
    for k, v in combination.items():
        if k not in _SETTINGS_FIELDS:
            setattr(run, k, v)
    return run
