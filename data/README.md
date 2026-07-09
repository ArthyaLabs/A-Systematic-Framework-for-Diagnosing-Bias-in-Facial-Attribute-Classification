# Dataset setup

## FairFace

1. Download from https://github.com/joojs/fairface
2. Place images under `data/fairface/images/`
3. Copy label CSVs to `data/fairface/labels/train.csv` and `val.csv`
4. Update `config/study.yaml` paths if your folder names differ

## CelebA

1. Download `img_align_celeba.zip`, `list_attr_celeba.txt`, `list_eval_partition.txt`
2. Extract images to `data/celeba/img_align_celeba/`
3. Place attribute and partition files in `data/celeba/`

## After download

```bash
python scripts/preprocess.py
```

This creates stratified metadata and MTCNN convex-hull masks in `data/processed/` and `data/masks/`.
