import inspect

import darts.models as M

from custom.custom_models import REGISTRY as CUSTOM_MODELS
from method_handlers import resolve_handler, BUILD_DEFAULTS

TYPE_SUPPORTS = ("numerical", "categorical")
BOTH = ["numerical", "categorical"]


def _trainer_kwargs(use_gpu):
    """pl_trainer_kwargs for torch models, for gpu if available"""
    if not use_gpu:
        return {"accelerator": "cpu", "enable_progress_bar": False}
    try:
        import torch

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")

            return {"accelerator": "gpu", 
                    "devices": 1, 
                    "enable_progress_bar": False}
    except Exception:
        pass
    print("[info] GPU requested but not available -> using CPU")
    return {"accelerator": "cpu", "enable_progress_bar": False}


def _accepts(cls, param):
    """check if a darts model class has a specific param"""
    return param in inspect.signature(cls.__init__).parameters


def _build_single(name, spec, n_epochs, seed, trainer_kwargs, out_len):
    """
    > (model, kind, opts) for one non-hybrid entry, or None (reason printed)
    
    > returns (model, kind, opts), ex.:

    LSTM ->
    (<RNNModel>, "neural", {
        "class": "RNNModel",
        "handler": handle_neural,
        "type_supports": ["numerical"], "encode_categorical": True,
        "handler_args": {},
        "params": {"model": "LSTM", "input_chunk_length": 50, "n_epochs": 30, "random_state": 1},
        "supports_mv": True,
    })

    FirstOrderMarkov ->
    (<FirstOrderMarkov>, "categorical", {
        "class": "FirstOrderMarkov",
        "handler": handle_refit,
        "type_supports": ["categorical"], "encode_categorical": True, 
        "handler_args": {},
        "params": {},
        "supports_mv": False,
    })
    
    """
    # find cls either in darts lib or in my custom models
    cls = CUSTOM_MODELS.get(spec["class"]) or getattr(M, spec["class"], None)
    if cls is None:
        print(f"[skip] {name}: class {spec['class']} not found (custom registry or darts)")
        return None

    # find pre-processing handler function applicable (order in method_handler.py)
    handler = resolve_handler(spec)
    if handler is None:
        if spec.get("handler"):
            print(f"[skip] {name}: handler '{spec['handler']}' not found in method_handlers.py")
        else:
            print(f"[skip] {name}: no handler set (set kind: or handler:)")
        return None

    kind = spec.get("kind")
    params = dict(spec.get("params") or {})

    # options going to backtest
    opts = {}
    opts["class"] = spec["class"]
    opts["handler"] = handler

    # which channel types the model natively takes
    type_supports = spec.get("type_supports", ["numerical"])
    if isinstance(type_supports, str):
        type_supports = [type_supports] # just in case allow jus str
    if not type_supports or any(t not in TYPE_SUPPORTS for t in type_supports):
        print(f"[skip] {name}: type_supports must be a list from {TYPE_SUPPORTS}, "
              f"got {spec.get('type_supports')!r}")
        return None
    opts["type_supports"] = list(type_supports)

    opts["encode_categorical"] = bool(spec.get("encode_categorical", True)) # default True

    # settings for the handler (ex. fit_epochs for handle_foundation)
    opts["handler_args"] = dict(spec.get("handler_args") or {})

    # params the handler needs the model built with (see BUILD_DEFAULTS)
    # order method config > config > darts default
    config_defaults = {"n_epochs": n_epochs, 
                       "random_state": seed,
                       "pl_trainer_kwargs": trainer_kwargs, 
                       "output_chunk_length": out_len} # general defaults taken from config 
    
    # set handler vars to config defaults 
    for pname in BUILD_DEFAULTS.get(handler, []):
        if pname == "output_chunk_length" and not _accepts(cls, pname):
            continue # only for models that take it (e.g. RNNModel doesn't)
        params.setdefault(pname, config_defaults[pname])

    # what the model is built with for the log 
    opts["params"] = {k: v for k, v in params.items() if k != "pl_trainer_kwargs"}

    try:
        model = cls(**params)
    except Exception as e:
        print(f"[skip] {name}: {spec['class']}() failed to build: {e}")
        return None

    # get these options from the model (after build)
    opts["supports_mv"] = model.supports_multivariate
    return model, kind, opts



def _build_hybrid(name, spec, methods_cfg, n_epochs, seed, trainer_kwargs, out_len):
    """
    > hybrid: true -> two models from components: {numeric: ..., categorical: ...}
    
    > returns only an opts dict, ex.:
    Hybrid_LSTM_Markov ->
    {
        "class": "RNNModel+FirstOrderMarkov",
        "params": {"numeric": "LSTM",
                    "categorical": "FirstOrderMarkov"},
        "components": {
            "numeric":     (<RNNModel>,         "neural",      {LSTM opts}),
            "categorical": (<FirstOrderMarkov>, "categorical", {Markov opts}),
        },
        "type_supports": ["numerical", "categorical"],
    }

    (only _backtest_hybrid ever goes into "components")
    """
    comps = spec.get("components") or {}
    built = {}
    for role in ("numeric", "categorical"):
        ref = comps.get(role)
        sub_spec = methods_cfg.get(ref)

        # checks
        if sub_spec is None:
            print(f"[skip] {name}: components.{role}: '{ref}' not in methods_config.yaml")
            return None
        if sub_spec.get("hybrid"):
            print(f"[skip] {name}: components.{role}: multiple hybrids")
            return None
        
        # build the single for numerical / categorical
        one = _build_single(ref, sub_spec, n_epochs, seed, trainer_kwargs, out_len)
        if one is None:
            print(f"[skip] {name}: component '{ref}' failed to build")
            return None # hybrid is skipeed if one of the two fails

        # the component must actually support its side
        needs = "numerical" if role == "numeric" else "categorical"
        if needs not in one[2]["type_supports"]:
            print(f"[skip] {name}: components.{role}: '{ref}' does not support {needs} "
                  f"(type_supports={one[2]['type_supports']})")
            return None
        built[role] = one

    opts = {
        "class": f"{built['numeric'][2]['class']}+{built['categorical'][2]['class']}",
        "params": {"numeric": comps["numeric"], "categorical": comps["categorical"]},
        "components": built,
        "type_supports": list(BOTH), # a hybrid covers both by construction
    }
    return opts


def build_models(model_names, methods_cfg, n_epochs, seed, use_gpu, out_len):
    """
    > Return a list of (name, model, kind, opts) tuples from method_config entries
    
    > models have one format for both (with some internal differences handled in  backtest next), ex.:

    ("LSTM",               <RNNModel>, "neural", {single opts})
    ("Hybrid_LSTM_Markov", None,       "hybrid", {hybrid opts})

    """
    trainer_kwargs = _trainer_kwargs(use_gpu) # use gpu if available and wanted
    models = []
    seen = set()

    for name in model_names:
        # exit check
        if not isinstance(name, str):
            print(f"[skip] model entry must be a name string, got: {name!r}")
            continue
        # dup check
        if name in seen:
            print(f"[skip] {name}: listed more than once")
            continue
        seen.add(name)

        if name not in methods_cfg:
            print(f"[skip] {name}: no entry in methods_config.yaml")
            continue

        spec = methods_cfg[name]
        if spec.get("hybrid"): # hybrid: true -> composition of two methods
            opts = _build_hybrid(name, spec, methods_cfg, n_epochs, seed, trainer_kwargs, out_len)
            if opts is not None:
                models.append((name, None, "hybrid", opts)) # normalize models list to 'single' format 
            continue

        one = _build_single(name, spec, n_epochs, seed, trainer_kwargs, out_len)
        if one is not None:
            model, kind, opts = one
            models.append((name, model, kind, opts))

    return models
