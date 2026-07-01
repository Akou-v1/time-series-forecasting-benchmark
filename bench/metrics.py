import darts.metrics as DM

from custom.custom_metrics import REGISTRY as CUSTOM_METRICS


def build_metrics(metric_names, metrics_cfg):
    """Return a list of (name, fn, needs_insample, params) tuples from metrics_config entries"""
    specs = []
    seen = set()

    for name in metric_names:
        # exit check
        if not isinstance(name, str):
            print(f"[skip] metric entry must be a name string, got: {name!r}")
            continue
        # dup check
        if name in seen:
            print(f"[skip] {name}: listed more than once")
            continue
        seen.add(name)

        if name not in metrics_cfg:
            print(f"[skip] {name}: no entry in metrics_config.yaml")
            continue

        # match metrics_config specs
        spec = metrics_cfg[name]
        # find fn either in darts.metrics or in my custom metrics
        fn = CUSTOM_METRICS.get(spec["fn"]) or getattr(DM, spec["fn"], None)
        if fn is None:
            print(f"[skip] {name}: fn {spec['fn']} not found (custom registry or darts.metrics)")
            continue

        needs_insample = bool(spec.get("needs_insample", False)) # flag for insampling 
        applies_to = spec.get("applies_to", "numeric") # numeric | categorical
        direction = spec.get("direction", "min") # min | max (which dir is the best for metric)
        params = dict(spec.get("params") or {})
        specs.append((name, fn, applies_to, needs_insample, direction, params))

    return specs
