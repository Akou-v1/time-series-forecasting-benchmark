from darts.dataprocessing.transformers import Scaler

# order:
#   1. handler: {function name} set in methods_config.yaml
#   2. a function called handle_{class} in this file (ex. handle_RNNModel)
#   3. the default for its kind (KIND_HANDLERS)


def handle_refit(model, series, split, horizon, stride, opts):
    """default: darts refits the model inside historical_forecasts (naive/statistical/categorical)"""
    return model.historical_forecasts(
        series,
        start=split,
        forecast_horizon=horizon,
        stride=stride,
        last_points_only=False,
        verbose=False,
    )


def handle_neural(model, series, split, horizon, stride, opts):
    """scale to [0, 1] (fit on train only), train once, backtest without retraining"""
    n = series.get_index_at_point(split) # same boundary historical_forecasts uses for start=split
    scaler = Scaler()
    scaler.fit(series[:n])
    scaled = scaler.transform(series)
    model.fit(scaled[:n])
    fc = model.historical_forecasts(
        scaled, start=split, forecast_horizon=horizon, stride=stride,
        retrain=False, last_points_only=False, verbose=False,
    )
    return [scaler.inverse_transform(f) for f in fc]


def handle_foundation(model, series, split, horizon, stride, opts):
    """zero-shot (fit_epochs 0) or few-shot finetune on the start of the series"""
    args = opts.get("handler_args", {})
    epochs = args.get("fit_epochs", 0)
    if epochs > 0: # few-shot
        frac = args.get("finetune_frac") or split
        n = series.get_index_at_point(frac)
        model.fit(series[:n], epochs=epochs)
    else: # zero-shot
        n = series.get_index_at_point(split)
        model.fit(series[:n], epochs=0)
    
    return model.historical_forecasts(
        series, start=split, forecast_horizon=horizon, stride=stride,
        retrain=False, last_points_only=False, verbose=False,
    )


# custom handler demos
def handle_Repeat_MV_Test(model, series, split, horizon, stride, opts):
    return handle_refit(model, series, split, horizon, stride, opts)


def handle_NumCat_MV_Test(model, series, split, horizon, stride, opts):
    return handle_refit(model, series, split, horizon, stride, opts)


KIND_HANDLERS = {
    "naive": handle_refit,
    "statistical": handle_refit,
    "categorical": handle_refit,
    "neural": handle_neural,
    "foundation": handle_foundation,
}

# These are important for already built Darts models, where a lot of vars need to be determined during runtime (cant be in config)
# For custom models just put everything in params (easiest solution), otherwise use same logic as here for during runtime vars
BUILD_DEFAULTS = {
    handle_neural: ["n_epochs", "random_state", "pl_trainer_kwargs", "output_chunk_length"],
    handle_foundation: ["pl_trainer_kwargs", "output_chunk_length"],
}


def resolve_handler(spec):
    """Return the handler for a methods_config entry or None if nothing matches"""
    explicit = spec.get("handler")
    if explicit:
        return globals().get(explicit)
    by_class = globals().get(f"handle_{spec['class']}")
    if by_class:
        return by_class
    return KIND_HANDLERS.get(spec.get("kind"))
