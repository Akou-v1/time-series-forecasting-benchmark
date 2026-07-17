import numpy as np
import numpy.typing
from darts.models.forecasting.forecasting_model import LocalForecastingModel


class CustomModel(LocalForecastingModel):
    # stupid model just adds 100 
    def __init__(self, window=100, value=100):
        super().__init__()
        self.window = window
        self.value = value

    @property
    def supports_multivariate(self):
        return False

    def fit(self, series, verbose=None):
        super().fit(series)
        y = series.univariate_values()
        w = min(self.window, len(y))
        self._mean = float(y[-w:].mean()) + 100
        return self

    def predict(self, n, num_samples=1, verbose=None, show_warnings=True, random_state=None):
        super().predict(n, num_samples)
        forecast = np.full((n, 1), self._mean, dtype=np.float32) # naive -> stupid
        return self._build_forecast_series(forecast)


# parent class for categorical baselines (simple, non-multi categorical solutions)
# More categorical methods can be added here that are better for multivariate num + cat forecasting 
class _CatBaseline(LocalForecastingModel):
    @property
    def supports_multivariate(self):
        return False

    @staticmethod
    def _codes(series):
        return series.univariate_values().astype(int)


class MajorityClass(_CatBaseline):
    """Predict the most frequent class seen in training (categorical NaiveMean)"""
    def fit(self, series, verbose=None):
        super().fit(series)
        y = self._codes(series)
        vals, counts = np.unique(y, return_counts=True)
        self._mode = int(vals[np.argmax(counts)])
        return self

    def predict(self, n, num_samples=1, verbose=None, show_warnings=True, random_state=None):
        super().predict(n, num_samples)
        return self._build_forecast_series(np.full((n, 1), self._mode, dtype=np.float32))


class SeasonalClass(_CatBaseline):
    """Predict the class from K steps ago (categorical SeasonalNaive)"""
    def __init__(self, K=1):
        super().__init__()
        self.K = K

    def fit(self, series, verbose=None):
        super().fit(series)
        y = self._codes(series)
        self._tail = y[-self.K:] if len(y) >= self.K else y
        return self

    def predict(self, n, num_samples=1, verbose=None, show_warnings=True, random_state=None):
        super().predict(n, num_samples)
        K = len(self._tail)
        out = np.array([self._tail[i % K] for i in range(n)], dtype=np.float32).reshape(-1, 1)
        return self._build_forecast_series(out)


class FirstOrderMarkov(_CatBaseline):
    """Roll the (Laplace-smoothed) most-likely transition forward from the last state"""
    def fit(self, series, verbose=None):
        super().fit(series)
        states = self._codes(series) # training series (integer coded)

        if len(states) > 0:
            num_states = int(states.max()) + 1 # number of distinct state
        else:
            num_states = 1

        # Transition matrix (with Laplace add one smoothing)
        transition_counts = np.ones((num_states, num_states))
        for i in range(len(states) - 1):
            current_state = states[i]
            next_state = states[i + 1]
            transition_counts[current_state, next_state] += 1

        # for each state, find more likely next state
        self._most_likely_next = []
        for a in range(num_states):
            self._most_likely_next.append(int(np.argmax(transition_counts[a])))

        self._num_states = num_states

        # forecasting start
        self._last_state = int(states[-1]) if len(states) > 0 else 0
        return self

    def predict(self, n, num_samples=1, verbose=None, show_warnings=True, random_state=None):
        super().predict(n, num_samples)

        forecast = []
        current_state = self._last_state
        # do horizon steps in the markov chain
        for _ in range(n):
            if 0 <= current_state < self._num_states:
                current_state = self._most_likely_next[current_state]
            forecast.append(current_state)

        forecast = np.array(forecast, dtype=np.float32).reshape(-1, 1)
        return self._build_forecast_series(forecast)


# Demo Custom Models:

# [numerical] + enc | [categorical] | [numerical] + no enc
class Repeat_MV_Test(LocalForecastingModel):
    """Repeat the last K rows for n steps"""
    def __init__(self, K=1):
        super().__init__()
        self.K = K

    @property
    def supports_multivariate(self):
        return True

    def fit(self, series, verbose=None):
        super().fit(series)
        vals = series.values()
        k = min(self.K, len(vals))
        self._tail = vals[-k:]
        return self

    def predict(self, n, num_samples=1, verbose=None, show_warnings=True, random_state=None):
        super().predict(n, num_samples)
        k = len(self._tail)
        out = np.array([self._tail[i % k] for i in range(n)], dtype=np.float32)
        return self._build_forecast_series(out)


# [numerical, categorical] mv test method
class NumCat_MV_Test(LocalForecastingModel):
    """
    Find the training row closest to the last one (euclidean, all channels together)
    and predict by just repeating the rows that followed it.
    """
    @property
    def supports_multivariate(self):
        return True

    def fit(self, series, verbose=None):
        super().fit(series)
        self._vals = series.values()
        return self

    def predict(self, n, num_samples=1, verbose=None, show_warnings=True, random_state=None):
        super().predict(n, num_samples)
        v, last = self._vals, self._vals[-1]
        if len(v) <= n: # too short -> just repeat the last row
            out = np.tile(last, (n, 1))
        else:
            d = ((v[:-n] - last) ** 2).sum(axis=1) # distance of every older row to now
            i = int(np.argmin(d)) # closest match
            out = v[i + 1 : i + 1 + n] # the rest after match
        return self._build_forecast_series(out.astype(np.float32))


REGISTRY = {
    "CustomModel": CustomModel,
    "MajorityClass": MajorityClass,
    "SeasonalClass": SeasonalClass,
    "FirstOrderMarkov": FirstOrderMarkov,
    "Repeat_MV_Test": Repeat_MV_Test,
    "NumCat_MV_Test": NumCat_MV_Test,
}
