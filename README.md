# VFM_Encoder_DINOv3

**Phase 2 item `DINOv3` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| DINOv3 | M03 representation.feature_embedding | none here (public pretrained weights) | inference only | pass | 0.776 (1 seed) |

## Method

Frozen DINOv3 encoder (timm `vit_base_patch16_dinov3.lvd1689m`), pooled feature, weighted kNN (k=20, cosine, T=0.07) object-identity accuracy; reference: the same kNN on raw 32 x 32 grey pixels. Weights are not redistributed (DINOv3 License (Meta)).

Paper: DINOv3 model card / paper (timm `vit_base_patch16_dinov3.lvd1689m`)

## Results (FL36 object crops from the GT boxes (6,000 trainval as memory, 2,000 test as queries))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| vfm_dinov3 | 777 | pass | kNN20_FL36crops | 0.776 | - -> - | 0.03 | pixel_knn=0.747, feat_dim=768, params_m=85.600, peak_vram_gb=0.990 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python vfm_knn.py --item DINOv3 --timm vit_base_patch16_dinov3.lvd1689m --name vfm_dinov3
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
