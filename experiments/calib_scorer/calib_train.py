"""Tune the Goswami et al. (CVPRW 2024) ViT-B/16 adapter on one base set and export its features.

--model target : all training images of the base classes (deployment).
--model epR    : the statistic rows of the pseudo-base classes of base-only pseudo-episode R (R = 0..5), built by the
                 frozen Arbiter selector (derive.build_episode). The selector's pseudo-new classes and all query rows
                 are excluded, so selection never sees a scorer trained on its pseudo-new classes.

Network, optimizer and transforms are the released code's (models/adam_adapter.py, utils/inc_net.py, utils/data.py;
exps/adam_adapter.json): backbone pretrained_vit_b16_224_adapter with AdaptFormer (ffn_num 64), cosine classifier,
SGD momentum 0.9, lr 0.01, weight decay 5e-4, cosine schedule to 0, 40 epochs, batch 48. Features are extracted in
eval mode with the released test transform. Images are taken in the natural order of the frozen CLIP caches
(verified by align_rows.py), so feature row i is cache row i.
"""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["cifar100", "cub200"])
ap.add_argument("--model", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--code", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

sys.path.insert(0, a.code)
from core import Bundle  # noqa: E402  (frozen Arbiter code: labels, base classes, episodes)
import derive  # noqa: E402
from multiscore_anchors import episode_anchor_config  # noqa: E402

torch.manual_seed(1993); np.random.seed(1993)
B = Bundle(a.dataset, need_maps=False, fill_missing_pair=True)
tr_y = B.tr_y.cpu()
nb = B.nb
if a.model == "target":
    train_rows = (tr_y < nb).nonzero(as_tuple=True)[0]
    pb_sha = None
else:
    r = int(a.model[2:])
    ep = derive.build_episode(B, r, episode_anchor_config(a.dataset, "fecam"))
    pb = ep[0]["pb_rows"]
    pb_sha = hashlib.sha1(pb.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    train_rows = pb.cpu()
classes = sorted(set(tr_y[train_rows].tolist()))
remap = {c: i for i, c in enumerate(classes)}

sys.path.insert(0, a.repo)
os.chdir(a.repo)
for _m in [m for m in sys.modules if m.split(".")[0] in ("utils", "backbone", "models")]:
    del sys.modules[_m]  # the frozen Arbiter code imports an unrelated top-level 'utils'
from utils.inc_net import SimpleVitNet  # noqa: E402

if a.dataset == "cifar100":
    d = pickle.load(open(Path(a.data) / "train", "rb"), encoding="latin1")
    t = pickle.load(open(Path(a.data) / "test", "rb"), encoding="latin1")
    TRAIN_IMG = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    TEST_IMG = t["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    load = lambda arr, i: Image.fromarray(arr[i])  # noqa: E731
    # utils/data.py iCIFAR224 / build_transform (no Normalize in common_trsf)
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(3. / 4., 4. / 3.)),
                                   transforms.RandomHorizontalFlip(p=0.5), transforms.ToTensor()])
    test_tf = transforms.Compose([transforms.Resize(256, interpolation=3), transforms.CenterCrop(224), transforms.ToTensor()])
else:
    root = Path(a.data)
    paths = dict(l.split() for l in open(root / "images.txt"))
    istr = dict(l.split() for l in open(root / "train_test_split.txt"))
    TRAIN_IMG = [str(root / "images" / paths[k]) for k in sorted(paths, key=int) if istr[k] == "1"]
    TEST_IMG = [str(root / "images" / paths[k]) for k in sorted(paths, key=int) if istr[k] == "0"]
    load = lambda arr, i: Image.open(arr[i]).convert("RGB")  # noqa: E731
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # utils/data.py iCUB200
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    test_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), norm])
assert len(TRAIN_IMG) == B.train_f.shape[0] and len(TEST_IMG) == B.test_f.shape[0]


class Rows(Dataset):
    def __init__(self, arr, rows, labels, tf):
        self.arr, self.rows, self.labels, self.tf = arr, list(map(int, rows)), labels, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.tf(load(self.arr, self.rows[i])), self.labels[i]


args = {"backbone_type": "pretrained_vit_b16_224_adapter", "ffn_num": 64, "model_name": "adam_adapter",
        "device": ["cuda"], "init_cls": len(classes)}
net = SimpleVitNet(args, True)
net.update_fc(len(classes))
net = net.cuda()
labels = [remap[int(c)] for c in tr_y[train_rows].tolist()]
loader = DataLoader(Rows(TRAIN_IMG, train_rows, labels, train_tf), batch_size=48, shuffle=True,
                    num_workers=a.workers, drop_last=False, persistent_workers=True)
opt = torch.optim.SGD(net.parameters(), momentum=0.9, lr=0.01, weight_decay=0.0005)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=0)
log = []
t0 = time.time()
for epoch in range(a.epochs):
    net.train()
    tot, corr, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        logits = net(x)["logits"]
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += float(loss) * len(y); corr += int((logits.argmax(1) == y).sum()); tot += len(y)
    sched.step()
    log.append({"epoch": epoch + 1, "loss": loss_sum / tot, "train_acc": corr / tot, "seconds": time.time() - t0})
    print(json.dumps(log[-1]), flush=True)


@torch.no_grad()
def extract(arr, rows):
    net.eval()
    dl = DataLoader(Rows(arr, rows, [0] * len(rows), test_tf), batch_size=128, shuffle=False, num_workers=a.workers)
    return torch.cat([net.extract_vector(x.cuda()).float().cpu() for x, _ in dl])


n_train = B.train_f.shape[0]
if a.model == "target":
    train_feats = extract(TRAIN_IMG, range(n_train))
    test_feats = extract(TEST_IMG, range(len(TEST_IMG)))
else:  # pseudo-episodes score base training rows only
    base_rows = (tr_y < nb).nonzero(as_tuple=True)[0]
    train_feats = torch.full((n_train, 768), float("nan"))
    train_feats[base_rows] = extract(TRAIN_IMG, base_rows)
    test_feats = None
out = {"dataset": a.dataset, "model": a.model, "pb_rows_sha1": pb_sha, "train_rows": train_rows.tolist(),
       "classes": classes, "train": train_feats.half() if False else train_feats, "test": test_feats,
       "log": log, "epochs": a.epochs, "torch": torch.__version__, "repo_commit": "fc4c232"}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
tmp = a.out + ".tmp"
torch.save(out, tmp)
os.replace(tmp, a.out)
print("SAVED", a.out, "train_rows", len(train_rows), "classes", len(classes), "seconds", round(time.time() - t0), flush=True)
