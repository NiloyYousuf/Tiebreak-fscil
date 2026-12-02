"""Map the rows of the frozen CLIP feature caches to image files.

The caches store no paths. We re-encode the images with CLIP ViT-B/16 in each dataset's natural order
(torchvision order for CIFAR-100; images.txt order split by train_test_split.txt for CUB-200) and match
each re-encoded image to its cached row within its class. Output: rows_<ds>.json with, for train and test,
the image reference of every cache row and the match statistics. No label or score is used beyond the
class label needed to restrict the match."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["cifar100", "cub200"])
ap.add_argument("--code", required=True)          # frozen v6 code dir
ap.add_argument("--data", required=True)          # dataset root
ap.add_argument("--out", required=True)
ap.add_argument("--probe", type=int, default=0)   # >0: only check the first N rows of each split in natural order
a = ap.parse_args()
sys.path.insert(0, a.code)
from core import Bundle  # noqa: E402
import clip  # noqa: E402

dev = "cuda"
B = Bundle(a.dataset, need_maps=False, fill_missing_pair=True)
cache = {"train": (B.train_f, B.tr_y), "test": (B.test_f, B.test_y)}
model, prep = clip.load("ViT-B/16", device=dev)
model.eval()


def natural(split):
    if a.dataset == "cifar100":
        import pickle
        d = pickle.load(open(Path(a.data) / ("train" if split == "train" else "test"), "rb"), encoding="latin1")
        imgs = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return [("cifar:%s:%d" % (split, i), imgs[i], int(y)) for i, y in enumerate(d["fine_labels"])]
    root = Path(a.data)
    paths = dict(l.split() for l in open(root / "images.txt"))
    istr = dict(l.split() for l in open(root / "train_test_split.txt"))
    lab = dict(l.split() for l in open(root / "image_class_labels.txt"))
    want = "1" if split == "train" else "0"
    ids = sorted((k for k in paths if istr[k] == want), key=int)
    return [("images/" + paths[k], None, int(lab[k]) - 1) for k in ids]


def load(item):
    ref, arr, _ = item
    if arr is not None:
        return Image.fromarray(arr)
    return Image.open(Path(a.data) / ref).convert("RGB")


@torch.no_grad()
def encode(items, bs=256):
    out = []
    for i in range(0, len(items), bs):
        x = torch.stack([prep(load(it)) for it in items[i:i + bs]]).to(dev)
        out.append(F.normalize(model.encode_image(x).float(), dim=-1))
    return torch.cat(out)


report = {"dataset": a.dataset}
for split in ("train", "test"):
    feats, labels = cache[split]
    items = natural(split)
    if len(items) != feats.shape[0]:
        raise SystemExit("%s %s: %d images vs %d cached rows" % (a.dataset, split, len(items), feats.shape[0]))
    if a.probe:
        n = a.probe
        z = encode(items[:n])
        diag = (z * feats[:n].float()).sum(1)
        lab_ok = float((torch.tensor([it[2] for it in items[:n]], device=dev) == labels[:n]).float().mean())
        report[split] = {"probe_n": n, "diag_cos_min": float(diag.min()), "diag_cos_mean": float(diag.mean()),
                         "label_agree": lab_ok}
        continue
    z = encode(items)
    ylab = torch.tensor([it[2] for it in items], device=dev)
    ref = [None] * feats.shape[0]
    best_all, gap_all = [], []
    for c in torch.unique(labels).tolist():
        rows = (labels == c).nonzero(as_tuple=True)[0]
        imgs = (ylab == c).nonzero(as_tuple=True)[0]
        if rows.numel() != imgs.numel():
            raise SystemExit("class %d: %d rows vs %d images" % (c, rows.numel(), imgs.numel()))
        S = feats[rows].float() @ z[imgs].T
        from scipy.optimize import linear_sum_assignment
        r, cidx = linear_sum_assignment(-S.cpu().numpy())
        top2 = S.topk(min(2, S.shape[1]), dim=1).values
        for i, j in zip(r, cidx):
            ref[int(rows[i])] = items[int(imgs[j])][0]
        best_all.append(S[torch.as_tensor(r), torch.as_tensor(cidx)])
        if S.shape[1] > 1:
            gap_all.append(top2[:, 0] - top2[:, 1])
    best = torch.cat(best_all)
    gap = torch.cat(gap_all)
    report[split] = {"rows": len(ref), "match_cos_min": float(best.min()), "match_cos_p01": float(best.quantile(0.01)),
                     "match_cos_mean": float(best.mean()), "rows_below_0.99": int((best < 0.99).sum()),
                     "gap_top2_min": float(gap.min()), "identity_order": all(ref[i] == items[i][0] for i in range(len(ref)))}
    report[split + "_refs"] = ref
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(report, open(a.out, "w"))
print(json.dumps({k: v for k, v in report.items() if not k.endswith("_refs")}))
