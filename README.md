# Age Detection CNN (Updated tech stack - Nov 2025)

This repository provides a modern PyTorch-based age detection pipeline (CNN backbone + transfer learning).
It includes training, dataset handling, and a FastAPI inference example.

**Highlights (Nov 2025):**
- PyTorch (>=2.4) with `torch.compile()` support for speedups.
- `timm` models (EfficientNet / ConvNeXt) for backbone.
- `albumentations` for augmentations.
- ONNX export example and FastAPI inference.
- Uses UTKFace dataset (not included) — download from Kaggle or UTKFace repo.

## Quick start (local)
1. Create virtual env: `python -m venv venv && source venv/bin/activate`
2. Install: `pip install -r requirements.txt`
3. Prepare dataset:
   - Put UTKFace images in `data/UTKFace/` (images named as `age_gender_ethnicity_date.jpg`)
4. Train:
   - `python train.py --data-dir data/UTKFace --epochs 10 --batch-size 32`
5. Run inference API:
   - `uvicorn inference_api:app --reload --port 8000`

## Files
- `model.py` - model & head (regression + classification stub)
- `dataset.py` - dataset loader & preprocessing
- `train.py` - training loop (PyTorch, optional torch.compile)
- `inference_api.py` - FastAPI for serving model
- `requirements.txt`, `Dockerfile`

## Notes
- Dataset not included due to size. Use UTKFace (https://susanqq.github.io/UTKFace/ or Kaggle).
- This is a template for research/learning. For production, add monitoring, batching, auth, and privacy checks.
