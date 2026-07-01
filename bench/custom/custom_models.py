import numpy as np
from darts.models.forecasting.forecasting_model import LocalForecastingModel


class CustomModel(LocalForecastingModel):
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


# kind = categorical, baselines 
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


REGISTRY = {
    "CustomModel": CustomModel,
    "MajorityClass": MajorityClass,
    "SeasonalClass": SeasonalClass,
    "FirstOrderMarkov": FirstOrderMarkov,
}
