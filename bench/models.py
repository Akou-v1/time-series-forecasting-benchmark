import hashlib
import inspect
import json

import darts.models as M

from custom.custom_models import REGISTRY as CUSTOM_MODELS


def _trainer_kwargs(use_gpu):
    """pl_trainer_kwargs for torch models, for gpu if available"""
    if not use_gpu:
        return {"accelerator": "cpu", "enable_progress_bar": False}
    try:
        import torch

        if torch.cuda.is_available():
            # use Tensor Cores on the GPU (small precision trade-off for speed)
            torch.set_float32_matmul_precision("high")
            return {"accelerator": "gpu", "devices": 1, "enable_progress_bar": False}
    except Exception:
        pass
    print("[info] GPU requested but not available -> using CPU")
    return {"accelerator": "cpu", "enable_progress_bar": False}


def _accepts(cls, param):
    """check if a darts model class has a specific param"""
    return param in inspect.signature(cls.__init__).parameters


def build_models(model_names, methods_cfg, n_epochs, seed, use_gpu, out_len):
    """Return a list of (name, model, kind, opts) tuples from method_config entries"""
    trainer_kwargs = _trainer_kwargs(use_gpu) # use gpu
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

        # match method_config specs
        spec = methods_cfg[name]
        # find cls either in darts lib or in my custom models
        cls = CUSTOM_MODELS.get(spec["class"]) or getattr(M, spec["class"], None)
        if cls is None:
            print(f"[skip] {name}: class {spec['class']} not found (custom registry or darts)")
            continue

        kind = spec["kind"]
        params = dict(spec.get("params") or {})

        # options carried in backtest
        opts = {} 
        opts["class"] = spec["class"]
        opts["params"] = dict(spec.get("params") or {})
        opts["params_hash"] = hashlib.sha1(
            json.dumps(opts["params"], sort_keys=True).encode()
        ).hexdigest()[:8]

        # handling per kind
        if kind == "naive":
            pass
        elif kind == "categorical":
            pass
        elif kind == "statistical":
            pass
        elif kind == "neural":
            params.setdefault("n_epochs", n_epochs)
            params.setdefault("random_state", seed)
            params.setdefault("pl_trainer_kwargs", trainer_kwargs)
            # output_chunk_length only for certain models
            if _accepts(cls, "output_chunk_length"):
                params.setdefault("output_chunk_length", out_len)
        elif kind == "foundation":
            params.setdefault("pl_trainer_kwargs", trainer_kwargs)
            params.setdefault("output_chunk_length", out_len)

            # fit params for later
            opts["fit_epochs"] = params.pop("fit_epochs", 0)
            opts["finetune_frac"] = params.pop("finetune_frac", None)
        else:
            print(f"[skip] {name}: unknown kind '{kind}'")
            continue

        try:
            model = cls(**params)
        except Exception as e:
            continue

        # get these options from the model (after build)
        opts["supports_mv"] = model.supports_multivariate
        opts["per_component"] = spec.get("per_component") # None -> auto-detect from supports_mv
        models.append((name, model, kind, opts))

    return models
