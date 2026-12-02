"""Fingerprint every tensor the derivation consumes, to locate a host divergence."""
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import Bundle, ROOT, SPECS, frozen  # noqa: E402


def h(t):
    if t is None:
        return "None"
    if not torch.is_tensor(t):
        return "not-tensor:%s" % type(t).__name__
    a = t.detach().cpu().contiguous()
    return "%s %s %s" % (
        tuple(a.shape),
        a.dtype,
        hashlib.sha256(a.numpy().tobytes()).hexdigest()[:16],
    )


ds = sys.argv[1] if len(sys.argv) > 1 else "cifar100"
b = Bundle(ds, need_maps=False, fill_missing_pair=True)
print("ROOT      :", ROOT)
for name in ("train_f", "test_f", "tr_y", "test_y", "H_all", "text_names"):
    print("%-11s: %s" % (name, h(getattr(b, name, None))))

cache = torch.load(ROOT / ("bimc_cache_%s.pt" % ds), map_location="cpu", weights_only=False)
for k in ("num_base", "beta", "lambda_i", "lambda_t", "tau"):
    print("cache.%-6s: %s" % (k, cache.get(k)))
print("cache.text_features:", h(cache.get("text_features")))
