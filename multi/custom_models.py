"""Custom model registry for the multivariate track.

Empty for now -- the multi benchmark relies on darts' built-in multivariate models.
`models.build_models` imports REGISTRY from here, so keep the name defined.

To add a custom multivariate model, subclass a darts forecasting model, set
`supports_multivariate = True`, and register it below, e.g.:

    from darts.models.forecasting.forecasting_model import LocalForecastingModel

    class MyModel(LocalForecastingModel):
        @property
        def supports_multivariate(self):
            return True
        ...

    REGISTRY = {"MyModel": MyModel}
"""

REGISTRY = {}
