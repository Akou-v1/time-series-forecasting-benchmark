import numpy as np


def dummy_metric(actual, pred, **kwargs):
    return float(pred.values().mean()) + 100


# Categorical metrics: with integer-code label arrays (y_true, y_pred)
def accuracy(y_true, y_pred, **kwargs):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.size == 0:
        return float("nan")
    return float((y_true == y_pred).mean())


def _f1_per_class(y_true, y_pred):
    out = {}
    for c in np.unique(np.concatenate([y_true, y_pred])):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp == 0:
            f1 = 0.0
        else:
            prec, rec = tp / (tp + fp), tp / (tp + fn)
            f1 = 2 * prec * rec / (prec + rec)
        out[c] = (f1, int((y_true == c).sum()))
    return out


def macro_f1(y_true, y_pred, **kwargs):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.size == 0:
        return float("nan")
    f1s = [f for f, _ in _f1_per_class(y_true, y_pred).values()]
    return float(np.mean(f1s)) if f1s else float("nan")


def weighted_f1(y_true, y_pred, **kwargs):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.size == 0:
        return float("nan")
    total = y_true.size
    s = sum(f * support for f, support in _f1_per_class(y_true, y_pred).values())
    return float(s / total) if total else float("nan")


def inverse_weighted_f1(y_true, y_pred, **kwargs):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.size == 0:
        return float("nan")
    weighted = [(f, 1.0 / support) for f, support in _f1_per_class(y_true, y_pred).values()
                if support > 0]
    z = sum(w for _, w in weighted)
    return float(sum(f * w for f, w in weighted) / z) if z else float("nan")


REGISTRY = {
    "DummyMetric": dummy_metric,
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "inverse_weighted_f1": inverse_weighted_f1,
}
