import numpy.typing
import numpy as np
from darts.models.forecasting.forecasting_model import LocalForecastingModel


class LocalLinearTrend(LocalForecastingModel):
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



REGISTRY = {
    "LocalLinearTrend": LocalLinearTrend,
}
