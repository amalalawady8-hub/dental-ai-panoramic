# Dental AI — panoramic radiograph analysis

Deep-learning pipeline for dental radiographs (mainly OPG / panoramic) built with PyTorch. It covers three computer-vision tasks on the same dataset:

1. **Classification** — five findings: caries, crown, impacted tooth, root canal treatment (rct), restoration.
2. **Object detection** — seven classes with bounding boxes: caries, crown, impacted tooth, rct, restoration, badly decayed, normal object.
3. **Segmentation** — binary mask of the annotated foreground region.

Everything is in one notebook: dataset discovery, validation, de-duplication, annotation parsing, class normalisation, grouped splits, preprocessing, training, model comparison, ablations, isolated test evaluation and inference export.

## Results

Measured on the held-out test sets of the run stored in this notebook. Every number below is copied from the run's own report files (`reports/final_completion.md`, `results/*_test_metrics.json`); nothing is rounded up.

| Task | Selected model | Test images | Metric | Result |
|---|---|---|---:|---|
| Classification (5 classes) | EfficientNet-B0 | 841 | Accuracy / macro F1 | **83.47 % / 61.93 %** |
| Object detection (7 classes) | RetinaNet ResNet50 | 2,395 | mAP@0.50 / mAP@0.50:0.95 | **27.22 % / 12.95 %** |
| Segmentation (binary) | U-Net | 5,523 | Dice / IoU | **66.53 % / 49.85 %** |

Classification per class (F1, test split of 841 images): impacted tooth 0.92, caries 0.82, rct 0.65, crown 0.63, restoration 0.08.

Detection per class (AP@0.50, test split of 2,395 images): impacted tooth 0.90, crown 0.57, restoration 0.19, normal object 0.15, rct 0.05, badly decayed 0.04, caries 0.00.

Segmentation: macro Dice 0.665, macro IoU 0.498, precision 0.763, recall 0.590, pixel accuracy 0.981.

Model selection was done on the validation split, then each winner was locked and evaluated once on the test split (`results/isolated_test_results.json`, `results/ablations.json`).

## Pipeline

| Stage | What it does |
|---|---|
| 01–05 | Inventory the attached dataset, decode and validate images, find byte/pixel duplicates (SHA-256 + perceptual hash), identify radiograph type (OPG / bitewing / intraoral) |
| 06–09 | Discover annotations (YOLO, VOC, COCO, mask files), validate coordinates, normalise labels through an explicit ontology, match each annotation to its image |
| 10–12 | Build an auditable master dataset, derive task-specific ground truth, assign one split per leakage group (70/15/15) |
| 13–14 | Aspect-preserving preprocessing (320 px classification, 416 px detection and segmentation) and class-imbalance analysis |
| 15–17 | Train classification (ResNet50, DenseNet121, EfficientNet-B0), detection (Faster R-CNN MobileNet, RetinaNet ResNet50) and segmentation (U-Net, U-Net++, DeepLabV3+ compact) |
| 18–20 | Compare models, analyse validation errors, run one controlled ablation per task, lock the winner and evaluate it on the test split |
| 21–22 | Export a standalone inference script, verify it on real images, write the final completion report |

## Data

Training data is the Kaggle dataset `amalalawady/dental` (not included in this repo).

- 61,197 files discovered, 44,503 images or masks, 36,315 valid radiographs, 0 unreadable, 436 extra exact duplicates removed.
- Modalities: OPG 24,551 · intraoral unspecified 1,899 · bitewing 100 · unknown 9,765.
- Usable ground truth per task: classification 2,936 images, detection 7,211 images (boxes), segmentation 13,820 OPG images (masks).
- Splits (train / validation / test): classification 1,619 / 476 / 841 · detection 3,754 / 1,062 / 2,395 · segmentation 6,412 / 1,885 / 5,523.

Full per-class counts: `reports/class_distribution.csv`. Split policy: `reports/splits.json`.

## Repository layout

```
notebook/dentel2027.ipynb      the full pipeline (75 cells)
reports/                       run reports: completion summary, counts, splits, class distribution
results/                       test metrics per task, per-class tables, model comparison, ablations
configurations/                the run's config: project, preprocessing, ontology, environment
inference/                     predict.py + model_runtime.py + optional Streamlit demo
visualizations/                figures produced by the run (confusion matrix, overlays, curves, class counts)
models/selection.json          which checkpoint won each task and with what settings
```

## Running it

**Notebook.** Open `notebook/dentel2027.ipynb` in Kaggle with a GPU (the run used a Tesla T4) and the `amalalawady/dental` dataset attached, or run it in Jupyter with the dataset available locally and point the two environment variables at it:

```bash
export DENTAL_INPUT=/path/to/dental
export DENTAL_OUTPUT=/path/to/working/dental_project
```

The run used Python 3.13, torch 2.11.0+cu130, torchvision 0.26.0, scikit-learn 1.6.1, Pillow 13.0.0 (see `configurations/environment.json`).

**Inference.** Put the trained weights next to the code (`inference/` and `models/` must stay siblings) and run:

```bash
python inference/predict.py image.jpg --modality OPG --output prediction_output
streamlit run inference/demo.py     # optional UI
```

The modality has to be declared explicitly, because the models were trained per radiograph type and the registry only covers the scopes it lists (`inference/registry.json`).

## Model weights

Not in this repository (the detection checkpoint alone is 130 MB). They are in the output of the Kaggle run, `dental_project/models/`:

- `classification_main_d6ca0238936c.pt` (EfficientNet-B0, 16 MB)
- `segmentation_main_289ab6c7b5c2.pt` (U-Net, 2 MB)
- `detection_main_281b99296a15.pt` (RetinaNet ResNet50, 130 MB)

## Limitations

- Each model was trained for 6 epochs and reports `pretrained = False`, so they were trained from random initialisation. These results are a floor, not a ceiling.
- Detection is the weakest task: mAP@0.50 is 27.22 % overall, caries and badly decayed are effectively not detected, and YOLO11n was never trained because Ultralytics was unavailable in the session.
- Segmentation is binary (annotated foreground vs background), not per-tooth and not per-lesion.
- Patient-level leakage could not be verified: the dataset has no reliable patient identifiers, so splits are grouped by image-level similarity only.
- The `restoration` class in classification has very little signal (F1 0.08).
- All results are on the project's own test splits. There is no external or clinical validation yet.

## Notes

- No patient images or annotations are redistributed here; the dataset stays on Kaggle and its source datasets keep their own licences.
- One cell in the notebook (the conclusion table) is a Markdown block saved as a code cell, so running the notebook end to end raises a `SyntaxError` there. Convert it to Markdown (or delete it) before running; the training code above it is unaffected.
