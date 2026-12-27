"""
Grid searches (Backtest/optimizer.py) for the web app. The spec is a run's (see runs.py) with a grid:

    {..., "grid": {"fast": [5, 10, 20], "pct_invest": [0.1, 0.2]}}

A grid name is a strategy param or a Settings field. Its values take the place of the one in params
or settings, and every combination is run. Each optimization gets a folder, <id>/:

    spec.json      the spec, with every Settings field filled in
    status.json    as for a run, plus total: the number of combinations. The state can also be
                   stopped, and the rows finished until then are kept
    strategy.txt   the strategy's file, as for a run
    results.jsonl  a line per finished combination, in the order they finish:
                   {values, statistics (summary's All), error}
    log.txt        what the process printed

With walk_forward in the spec it is a walk-forward test (Backtest/walk_forward.py) instead:

    {..., "walk_forward": {"train_months": 60, "test_months": 12, "sort_by": "Net profit", "anchored": false}}

It has windows.json instead of results.jsonl: a row per window, {train: [first, last day], test: [first, last
day], values, statistics: {Train ..., Test ...}}. Its joined result is saved as a run, and the
status gets run, that run's id, and progress, how many of the total runs are finished.

One optimization runs at a time, the others wait. Each has a process of its own, which starts
workers for the combinations, so it doesn't hold up the runs. The server holds the
process's stdin open, and the process stops when that closes: that is how stop() works, and why
nothing is left running when the server ends.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures.process import BrokenProcessPool
from math import prod

from Backtest.data_reader import ReaderFactory
from Backtest.optimizer import grid_combinations, run_grid
from Backtest.settings import Settings
from Backtest.statistics import UNITS
from Backtest.walk_forward import make_windows, walk_forward
from .runs import (DONE, FAILED, QUEUED, RUNNING, JobFolder, _check, _check_param, _json_number, _now, _read_json,
                   _save_code, _set_status, _write_json, check_needs, save_finished_run, strategy_params)
from .strategy_code import load_strategy

STOPPED = "stopped"
MAX_COMBINATIONS = 1000


class OptimizationService(JobFolder):
    """
    - folder:  where the optimizations are saved
    - workers: processes for the combinations, each with its own copy of the prices. 0 runs
               everything in submit, before it returns, for tests and debugging
    - runs:    RunService's folder, where the results of walk-forward tests go
    """
    def __init__(self, folder, workers=4, runs=None):
        super().__init__(folder)
        self.runs = runs
        self.workers = workers
        self._queue = queue.Queue()
        self._thread = None
        # the optimization that is running, and its process
        self._current = None
        self._process = None
        self._lock = threading.Lock()

    def submit(self, spec):
        """Checks the spec, saves it and queues it. Returns the id. Raises as RunService.submit."""
        spec = _check_grid(spec)
        if "walk_forward" in spec and self.runs is None:
            raise ValueError("a walk-forward test needs a folder for its run")
        job_id, folder = self._create(spec)
        _set_status(folder, QUEUED, total=_size(spec["grid"]))
        if self.workers == 0:
            _set_status(folder, RUNNING, started=_now())
            _optimize(folder, workers=0, runs=self.runs)
            return job_id
        self._queue.put(job_id)
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()
        return job_id

    def stop(self, job_id):
        """Stops a queued or running optimization. A running one finishes the runs it is in first."""
        with self._lock:
            if self._current == job_id:
                self._process.stdin.close()
            elif self.status(job_id)["state"] == QUEUED:
                _set_status(self._path(job_id), STOPPED, finished=_now())

    def results(self, job_id):
        """The finished combinations: [{values, statistics, error}]"""
        path = os.path.join(self._path(job_id), "results.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as file:
            # the last line may be only half written
            return [json.loads(line) for line in file if line.endswith("\n")]

    def windows(self, job_id):
        """The windows of a walk-forward test, empty until it is done."""
        path = os.path.join(self._path(job_id), "windows.json")
        return _read_json(path) if os.path.exists(path) else []

    def _work(self):
        while True:
            job_id = self._queue.get()
            folder = self._path(job_id)
            try:
                self._run(job_id, folder)
            except Exception:
                _set_status(folder, FAILED, finished=_now(), error=traceback.format_exc())

    def _run(self, job_id, folder):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
        log_path = os.path.join(folder, "log.txt")
        with open(log_path, "wb") as log:
            with self._lock:
                if self.status(job_id)["state"] != QUEUED:
                    return   # stopped while it waited
                _set_status(folder, RUNNING, started=_now())
                self._process = subprocess.Popen(
                    [sys.executable, "-c", "from Middleware.optimizations import _main; _main()",
                     os.path.abspath(folder), str(self.workers), os.path.abspath(self.runs or "")],
                    stdin=subprocess.PIPE, stdout=log, stderr=log, env=environment)
                self._current = job_id
            code = self._process.wait()
            with self._lock:
                self._current = None
                self._process.stdin.close()
        # it saves its own errors, so this is a process that died
        if self.status(job_id)["state"] == RUNNING:
            with open(log_path, encoding="utf-8", errors="replace") as log:
                _set_status(folder, FAILED, finished=_now(),
                            error=f"the process stopped with code {code}\n{log.read()[-5000:]}")


def _size(grid):
    return prod(len(values) for values in grid.values())


def _check_grid(spec):
    """The spec with defaults filled in, or ValueError. Every value is checked before any run."""
    checked = _check(spec)
    grid = spec.get("grid")
    if not isinstance(grid, dict) or not grid:
        raise ValueError("choose at least one param or setting, with the values to try")
    strategy = load_strategy(checked["strategy"])
    defaults = strategy_params(strategy)
    clean = {}
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name} has no values")
        clean[name] = list(dict.fromkeys(values))
    if _size(clean) > MAX_COMBINATIONS:
        raise ValueError(f"{_size(clean):,} combinations, at most {MAX_COMBINATIONS:,} are allowed")
    for name in [*clean, *checked["params"]]:
        if name in defaults and name in checked["settings"]:
            raise ValueError(f"'{name}' is both a param of {strategy.__name__} and a setting, rename the param")
    for name, values in clean.items():
        if name in checked["settings"]:
            continue
        if name not in defaults:
            raise ValueError(f"'{name}' is neither a setting nor a param of {strategy.__name__}: {sorted(defaults)}")
        for value in values:
            _check_param(strategy, name, value, defaults[name])
    # settings are checked together, since one can depend on another
    settings = {name: values for name, values in clean.items() if name in checked["settings"]}
    for combination in grid_combinations(settings):
        try:
            check_needs(strategy, Settings(**{**checked["settings"], **combination}))
        except (TypeError, ValueError) as error:
            changed = ", ".join(f"{name}={value}" for name, value in combination.items())
            raise ValueError(f"{changed}: {error}") from error
    checked["grid"] = clean
    if spec.get("walk_forward") is not None:
        checked["walk_forward"] = _check_walk_forward(spec["walk_forward"], clean)
    return checked


def _check_walk_forward(options, grid):
    names = {"train_months", "test_months", "sort_by", "anchored"}
    if not isinstance(options, dict) or not set(options) <= names:
        raise ValueError(f"walk_forward takes {sorted(names)}")
    options = {"sort_by": "Net profit", "anchored": False, **options}
    for name in ("train_months", "test_months"):
        months = options.get(name)
        if not isinstance(months, int) or isinstance(months, bool) or not 1 <= months <= 1200:
            raise ValueError(f"{name.replace('_', ' ')} must be a whole number from 1 to 1200")
    if options["sort_by"] not in UNITS:
        raise ValueError(f"can't choose by {options['sort_by']!r}")
    if not isinstance(options["anchored"], bool):
        raise ValueError("anchored must be true or false")
    if "start_amount" in grid:
        raise ValueError("start_amount can't be varied: each test period starts with what the last one ended with")
    return options


def _optimize(folder, workers, should_stop=lambda: False, runs=None):
    """Runs the optimization saved in folder, adding a line to results.jsonl for each combination."""
    try:
        spec = _read_json(os.path.join(folder, "spec.json"))
        strategy = load_strategy(spec["strategy"])
        _save_code(folder, spec["strategy"])   # it may have been edited while this was queued
        reader = ReaderFactory(spec["data"]["reader"], spec["data"]["path"])
        frames = dict(reader.read_data(key) for key in reader.keys)
        if "walk_forward" in spec:
            _walk_forward(folder, spec, strategy, frames, workers, should_stop, runs)
            return
        combinations = grid_combinations(spec["grid"])
        finished_runs = run_grid(strategy, frames, [{**spec["params"], **combination} for combination in combinations],
                        Settings(**spec["settings"]), min(workers, len(combinations)), should_stop=should_stop)
        finished = 0
        with open(os.path.join(folder, "results.jsonl"), "a", encoding="utf-8") as file:
            for i, summary, error in finished_runs:
                if isinstance(error, BrokenProcessPool):
                    raise error   # a worker died, so no other combination can run either
                statistics = summary and {name: _json_number(value) for name, value in summary.items()}
                file.write(json.dumps({"values": combinations[i], "statistics": statistics,
                                       "error": error and f"{type(error).__name__}: {error}"}) + "\n")
                file.flush()
                finished += 1
        _set_status(folder, DONE if finished == len(combinations) else STOPPED, finished=_now())
    except Exception:
        _set_status(folder, FAILED, finished=_now(), error=traceback.format_exc())


def _walk_forward(folder, spec, strategy, frames, workers, should_stop, runs):
    """Runs the walk-forward test saved in folder, and saves its windows and its run."""
    options = spec["walk_forward"]
    try:
        make_windows(frames, options["train_months"], options["test_months"], options["anchored"])
    except ValueError as error:
        # the periods don't fit the prices: the reason is enough, without a traceback
        _set_status(folder, FAILED, finished=_now(), error=str(error))
        return
    saved = 0

    def progress(finished, total):
        nonlocal saved
        # twice a second is enough for the page
        if finished in (0, total) or time.monotonic() - saved > 0.5:
            saved = time.monotonic()
            _set_status(folder, RUNNING, progress=finished, total=total)

    fixed = {name: [value] for name, value in spec["params"].items()}
    tested = walk_forward(strategy, ReaderFactory("at", frames), {**fixed, **spec["grid"]}, settings=Settings(**spec["settings"]),
                          workers=workers, should_stop=should_stop, progress=progress, **options)
    if tested is None:
        _set_status(folder, STOPPED, finished=_now())
        return
    # plain values, since pandas makes its own types of them
    windows = json.loads(tested.windows.to_json(orient="records", date_format="iso"))
    _write_json(os.path.join(folder, "windows.json"), [{
        "train": [row["Train start"][:10], row["Train end"][:10]], "test": [row["Test start"][:10], row["Test end"][:10]],
        "values": {name: row[name] for name in spec["grid"]},
        "statistics": {name: _json_number(value) for name, value in tested.windows.loc[i].items()
                       if name.split(" ", 1)[-1] in UNITS and name.startswith(("Train ", "Test "))},
    } for i, row in enumerate(windows)])
    run_spec = {name: spec[name] for name in ("strategy", "settings", "params", "data")}
    run_id = save_finished_run(runs, {**run_spec, "walk_forward": {**options, "varied": list(spec["grid"])}}, tested.result, folder)
    _set_status(folder, DONE, finished=_now(), run=run_id)


def _main():
    """The process of one optimization: folder, workers and the folder of the runs are its arguments."""
    closed = threading.Event()
    # the workers get an empty stdin: on Windows a process hangs as it starts if its stdin is a pipe
    # that is being read
    pipe = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)

    def wait_for_the_server():
        # returns when the server closes the pipe or ends
        os.read(pipe, 1)
        closed.set()
    threading.Thread(target=wait_for_the_server, daemon=True).start()
    _optimize(sys.argv[1], int(sys.argv[2]), closed.is_set, sys.argv[3])
