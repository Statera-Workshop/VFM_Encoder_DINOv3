"""
S-inference of Phase 2 visual foundation encoders (01_Advanced_Visual_Foundation_Models) with public weights (timm).

Input: FL36 object crops from the GT boxes (10 % padding, square, resized to the model's input size, model's own
normalisation). trainval crops form the memory bank, test crops are queries. Output check: the frozen pooled feature
is finite with the expected dimension; quality check: weighted kNN (k=20, cosine, T=0.07, as in DINO) object-identity
accuracy. This is a representation probe (M03), not a classification model: nothing is trained.
Reference: the same kNN on raw 32x32 grey pixels. Pass: completed and kNN accuracy >= 0.10 (chance 1/36 = 0.028).
"""

import argparse
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import p2common as P

NAMES = ("tshirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle_boot",
         *[chr(ord("A") + i) for i in range(26)])


def crops(split, limit, seed=777):
    root = P.FL36
    ids = [x for x in (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split() if x]
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    cls = {n.lower(): k for k, n in enumerate(NAMES)}
    ims, ys = [], []
    for i in ids:
        img = cv2.cvtColor(cv2.imread(str(root / "JPEGImages" / f"{i}.jpg")), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        for obj in ET.parse(root / "Annotations" / f"{i}.xml").getroot().iter("object"):
            c = cls.get(obj.find("name").text.strip().lower())
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = [float(bb.find(k).text) - 1 for k in ("xmin", "ymin", "xmax", "ymax")]
            cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.2 / 2
            a, b, c2, d = int(max(cx - s, 0)), int(max(cy - s, 0)), int(min(cx + s, W)), int(min(cy + s, H))
            if c is None or c2 <= a or d <= b:
                continue
            ims.append(cv2.resize(img[b:d, a:c2], (112, 112), interpolation=cv2.INTER_AREA))
            ys.append(c)
            if len(ims) >= limit:
                return np.stack(ims), np.array(ys)
    return np.stack(ims), np.array(ys)


def knn(train_f, train_y, test_f, test_y, k=20, temp=0.07, nc=36):
    correct = 0
    for i in range(0, len(test_f), 512):
        sim = test_f[i:i + 512] @ train_f.T
        w, idx = sim.topk(k, dim=1)
        votes = torch.zeros(sim.shape[0], nc, device=sim.device)
        votes.scatter_add_(1, train_y[idx], (w / temp).exp())
        correct += (votes.argmax(1) == test_y[i:i + 512]).sum().item()
    return correct / len(test_f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timm", required=True, help="timm model name with pretrained tag")
    ap.add_argument("--name", required=True)
    ap.add_argument("--item", required=True, help="Phase 2 item name, e.g. DINOv3")
    ap.add_argument("--train-crops", type=int, default=6000)
    ap.add_argument("--test-crops", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()

    def body(job):
        import timm
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model = timm.create_model(a.timm, pretrained=True, num_classes=0).to(dev).eval()
        except Exception as e:     # noqa: BLE001  (gated, network, unknown name, old timm)
            job.extra(error=f"{type(e).__name__}: {str(e)[:300]}", timm_version=timm.__version__)
            job.finish(None, "blocked", "download_or_load")
            return
        cfg = timm.data.resolve_data_config({}, model=model)
        size = cfg["input_size"][-1]
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        tr_x, tr_y = crops("trainval", a.train_crops)
        te_x, te_y = crops("test", a.test_crops)

        def feats(xs):
            out = []
            for i in range(0, len(xs), a.bs):
                x = torch.from_numpy(xs[i:i + a.bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
                x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    f = model((x - mean) / std)
                out.append(f.float())
            return torch.cat(out)
        t0 = time.time()
        ftr = feats(tr_x)
        fte = feats(te_x)
        sec = time.time() - t0
        finite = bool(torch.isfinite(ftr).all() and torch.isfinite(fte).all())
        ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
        ytr, yte = torch.from_numpy(tr_y).to(dev), torch.from_numpy(te_y).to(dev)
        acc = knn(ftr, ytr, fte, yte)

        def pix(xs):
            g = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (32, 32)) for x in xs]).astype(np.float32)
            t = torch.from_numpy(g.reshape(len(g), -1)).to(dev)
            return F.normalize(t - t.mean(1, keepdim=True), dim=1)
        pacc = knn(pix(tr_x), ytr, pix(te_x), yte)
        job.extra(item=a.item, timm=a.timm, timm_version=timm.__version__, input_size=size, feat_dim=ftr.shape[1],
                  params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1), finite=finite,
                  crops_per_s=round((len(tr_x) + len(te_x)) / max(sec, 1e-6), 1), train_crops=len(tr_x),
                  test_crops=len(te_x), pixel_knn=round(pacc, 4))
        if not finite:
            job.finish(acc, "fail", "non_finite_features")
            return
        job.finish(acc)

    P.run_guarded(lambda: P.Job(a.name, "VFM", "S-infer", "kNN20_FL36crops", baseline=1 / 36,
                                criteria={"metric_min": 0.10}), body)


if __name__ == "__main__":
    main()
