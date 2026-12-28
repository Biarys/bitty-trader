from abc import ABC, abstractmethod
import logging
import os
import pandas as pd

from Backtest import constants as C

logger = logging.getLogger(__name__)
# warnings already given in this process, so that an optimization doesn't repeat them on every run
_warned = set()


def warn_missing(name, data):
    """
    Warns about empty prices or volume between an asset's first and last bar. Indicators can go
    empty there: TA-Lib's moving averages stay empty on every later bar, so the asset stops trading.
    """
    for column in (C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.VOLUME):
        if column not in data.columns:
            continue
        empty = data[column].isna().to_numpy()
        if not empty.any() or empty.all():
            continue
        # empty bars before the first value or after the last one aren't gaps
        filled = (~empty).nonzero()[0]
        gaps = empty[filled[0]:filled[-1]].nonzero()[0] + filled[0]
        if not len(gaps):
            continue
        message = (f"{name} has no {column} on {len(gaps)} bar(s), the first on {data.index[gaps[0]]}. "
                   "Indicators can be empty from there on.")
        if message not in _warned:
            _warned.add(message)
            logger.warning(message)


def prepare_data(data, name, runs_at, use_complete_candles_only=True):
    """
    Aggregates intraday bars into daily OHLCV candles.
    Only used in real-time trading mode.

    Parameters:
        data:     dict of DataFrames keyed by asset name
        name:     key of the asset to prepare
        runs_at:  datetime the backtest was triggered (used to trim incomplete bars)
        use_complete_candles_only: drop the last bar if it isn't finished yet

    Returns:
        DataFrame of daily OHLCV bars
    """
    logger.info(f"Preparing data for {name} - {runs_at}")

    temp = pd.DataFrame(columns=data[name].columns)
    temp.index.name = C.DATE
    temp[C.OPEN] = data[name][C.OPEN].groupby(C.DATE).nth(0)
    temp[C.HIGH] = data[name][C.HIGH].groupby(C.DATE).max()
    temp[C.LOW] = data[name][C.LOW].groupby(C.DATE).min()
    temp[C.CLOSE] = data[name][C.CLOSE].groupby(C.DATE).nth(-1)

    # TODO: volume needs to change for forex etc (volume of -1 makes sum wrong)
    temp[C.VOLUME] = data[name][C.VOLUME].groupby(C.DATE).sum()

    if use_complete_candles_only:
        # drop the last (incomplete) bar if it matches the current run time
        if pd.Timestamp(runs_at.replace(second=0, microsecond=0)) == temp.iloc[-1].name:
            temp = temp.loc[:runs_at].iloc[:-1]
            logger.warning(f"Last bar for {name} at {runs_at} was cut (incomplete candle)")

    return temp

class BaseReader(ABC):
    def __init__(self, path):
        self.path = path
        self.keys = self.get_keys()
        logger.info(f"Initialized {self.__class__.__name__} with path: {self.path}")

    @abstractmethod
    def get_keys(self):
        pass

    @abstractmethod
    def read_data(self, key):
        pass

def symbol_name(key):
    """The symbol of a reader's key. The keys of a folder of CSVs are file names."""
    return key.split(".csv")[0]


def _read_csv(path):
    """A CSV of prices by date. One without the columns every backtest needs raises ValueError."""
    data = pd.read_csv(path)
    missing = [name for name in (C.DATE, C.OPEN, C.HIGH, C.LOW, C.CLOSE) if name not in data.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)} has no column {', '.join(missing)}. The first line must name "
                         f"Date, Open, High, Low and Close, spelled like this. It names {', '.join(map(str, data.columns[:10]))}")
    data = data.set_index(C.DATE)
    data.index = pd.to_datetime(data.index)
    return data


class HDFReader(BaseReader):
    def get_keys(self):
        import h5py
        with h5py.File(self.path, "r") as data:
            return list(data.keys())

    def read_data(self, stock):
        return (stock, pd.read_hdf(self.path, stock))

class CSVReader(BaseReader):
    def get_keys(self):
        if not os.path.isfile(self.path):
            raise ValueError(f"there is no file {self.path!r}")
        return [os.path.basename(self.path).split(".")[0]]

    def read_data(self, stock):
        return (stock, _read_csv(self.path))

class CSVFilesReader(BaseReader):
    def get_keys(self):
        if not os.path.isdir(self.path):
            raise ValueError(f"there is no folder {self.path!r}")
        # other files and folders next to the prices aren't stocks
        return sorted(entry.name for entry in os.scandir(self.path) if entry.is_file() and entry.name.lower().endswith(".csv"))

    def read_data(self, file):
        return (symbol_name(file), _read_csv(os.path.join(self.path, file)))

class ATReader(BaseReader):
    def __init__(self, data):
        self.data = data
        super().__init__(path=None)

    def get_keys(self):
        return self.data.keys()

    def read_data(self, stock):
        return (stock, self.data[stock])

class ReaderFactory:
    """
    Reads prices for a backtest: ReaderFactory("csv_files", "Tests/MultiCharts/data", symbols=["AAPL", "JPM"]).
    symbols chooses some of the assets, None is all of them.
    """
    def __init__(self, file_type, path_or_data, symbols=None):
        self.reader = self._get_reader(file_type, path_or_data)
        self.keys = self.reader.keys if symbols is None else self._choose(symbols)

    def _choose(self, symbols):
        if not isinstance(symbols, (list, tuple, set)) or not symbols:
            raise ValueError("symbols must be a list with at least one symbol")
        keys = {symbol_name(key): key for key in self.reader.keys}
        missing = [str(symbol) for symbol in symbols if symbol not in keys]
        if missing:
            raise ValueError(f"no prices for {', '.join(missing[:10])}" + (f" and {len(missing) - 10} more" if len(missing) > 10 else ""))
        # in the reader's order, so the result doesn't depend on how they were listed
        return [key for name, key in keys.items() if name in symbols]

    def _get_reader(self, file_type, path_or_data):
        file_type = file_type.lower()
        if file_type == "hdf":
            return HDFReader(path_or_data)
        elif file_type == "csv_file":
            return CSVReader(path_or_data)
        elif file_type == "csv_files":
            return CSVFilesReader(path_or_data)
        elif file_type == "at":
            return ATReader(path_or_data)
        else:
            raise ValueError(f"Unsupported file_type: {file_type}")

    def read_data(self, key):
        name, data = self.reader.read_data(key)
        warn_missing(name, data)
        return name, data
