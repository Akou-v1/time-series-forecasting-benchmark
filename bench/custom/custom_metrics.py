def dummy_metric(actual, pred, **kwargs):
    return float(pred.values().mean()) + 100


REGISTRY = {
    "DummyMetric": dummy_metric,
}
