# QGAFF code release v1.0.1

This is the minimal code for the QGAFF feature-fusion module and the QGAFF-guided channel-attention adapter for a
YOLOv8n space-debris detector. In all reported experiments the circuit is replaced by its classical cos/sin
surrogate (`qgaff/qgaff_model.py`). The PennyLane circuit is in `qgaff/quantum_circuit.py`.

**Not included:** trained weights (the YOLOv8n detector `runs/detect/train3/weights/best.pt` and the adapter
checkpoints), datasets, extracted features and results. Download the datasets yourself (links below) and supply
the detector weights at the path given in the "Expected layout" section.

## Setup

Python 3.14.2, CPU. Install the pinned packages:

```
pip install -r requirements.txt
```

Run every script **from this folder (the release root)** as a module, e.g. `python -m scripts.eval_adapter --variant V0`.
This puts `qgaff/` on the import path without installing anything. All data paths are relative to this folder.

## Files

| File | Purpose |
|---|---|
| `qgaff/qgaff_model.py` | `QGAFFModel`: compression θ = (π/2)·tanh(W_c f + b_c) (256→4), cos/sin surrogate of the 4-qubit circuit, fusion BN(Linear(260→32)), classifier head. `CenterLoss`. |
| `qgaff/quantum_circuit.py` | PennyLane circuit (AngleEmbedding + 2 StronglyEntanglingLayers, 4 qubits) and `QuantumFusionModel`. Not used for the reported numbers. |
| `qgaff/adapter.py` | Channel-attention adapter (Eqs. 15–17): per-scale MLP 32→64→C_s (W2 = 0, b2 = −4 at start), F′ = F ⊙ (1 + a). Variants V1 (linear z), V2 (QGAFF z), V3 (a = 0). Hooks on layer 8 (GAP) and on the Detect head. |
| `qgaff/baselines.py` | `SimpleMLP` classical baseline (used by `eval_separability.py`). |
| `qgaff/__init__.py` | Package exports. |
| `scripts/spark_csv_to_yolo.py` | Converts the SPARK CSV boxes, which are `[row_min, col_min, row_max, col_max]` (rows first), to YOLO labels in `spark_yolo/labels_rowcol/<split>/`. |
| `scripts/spark_labels_rowcol.py` | Links the SPARK images and the corrected row/column labels (`spark_yolo/labels_rowcol/`) through Windows directory junctions and writes image lists, so Ultralytics reads the corrected labels. |
| `scripts/extract_features_roboflow.py` | Layer-8 GAP features (256-d) of the Roboflow validation split → `roboflow_quantum_fusion/`. |
| `scripts/extract_features_spark.py` | Class-balanced SPARK subset (70 val images per class, seed 42, 770 images) with ground-truth labels and its layer-8 GAP features → `spark_balanced/`. |
| `scripts/eval_separability.py` | Raw features vs SimpleMLP vs QGAFF on the balanced SPARK subset: stratified 70/30 split (random_state 42), seeds 0/7/42, CE + 0.3·CenterLoss, test-split cosine silhouette and accuracy → `results/spark_balanced_eval.json`. |
| `scripts/train_adapter.py` | Trains the adapter (V1 or V2) on the Roboflow train split with the detector frozen: AdamW 1e-3, batch 8, 640 px, best validation mAP@0.5:0.95 kept → `runs/adapter/<name>/`. |
| `scripts/eval_adapter.py` | Evaluates V0/V1/V2/V3 (conf 0.001, IoU 0.7, 640 px) on the Roboflow test and valid splits, on the SPARK 300-image subset with corrected labels (zero-shot), and on the Roboflow test split with Gaussian noise σ = 0.05 (seeds 0/1/2) → `results/adapter_results.jsonl`. Also holds the helpers shared with `train_adapter.py`. |
| `scripts/cross_domain_eval.py` | The original cross-domain check (`data_cross.yaml`, conf 0.25). It does **not** produce the zero-shot SPARK numbers in the revised manuscript; use `eval_adapter.py --variant V0` for those. |

## Pipeline order

1. **Labels:** `python -m scripts.spark_csv_to_yolo` (writes `spark_yolo/labels_rowcol/<split>/`), then
   `python -m scripts.spark_labels_rowcol`.
2. **Features:** `python -m scripts.extract_features_roboflow` and `python -m scripts.extract_features_spark`.
3. **QGAFF (feature space):** `python -m scripts.eval_separability` trains QGAFF and the MLP baseline on the
   539 training images of the balanced SPARK subset and scores the 231 test images.
4. **Adapter:** `python -m scripts.train_adapter --variant V2 --epochs 10 --seed 0 --name V2_s0`. Repeat for seeds
   7 and 42 and for `--variant V1`. Inside the adapter the QGAFF branch is trained jointly from scratch through the
   detection loss; it does not load the step-3 model.
5. **Evaluation:** `python -m scripts.eval_adapter --variant V0`, `--variant V3`, then
   `--variant V2 --run V2_s0` (and the other runs).

## Expected layout (relative to this folder)

```
runs/detect/train3/weights/best.pt                  trained YOLOv8n detector (not included)
Roboflow Dataset/{train,valid,test}/{images,labels}  Roboflow export (2,105 / 239 / 123 images)
spark-2022-stream-1/labels/{train,val}.csv           SPARK 2022 stream-1 labels
spark-2022-stream-1/{train/train,val/val}/*.jpg      SPARK images
spark-2022-stream-1/val_subset/images/*.jpg          300 randomly selected SPARK val images (zero-shot detection)
spark_yolo/labels_rowcol/{train,val}/*.txt           corrected SPARK labels (step 1)
```

Scratch files (local split copies, noisy test sets, SPARK yaml) go to `./work`, or to `$QGAFF_WORK_DIR` if set.
`spark_labels_rowcol.py` writes its junctions to `~/spark_rowcol_links`. The junctions (`mklink /J`) make both
`spark_labels_rowcol.py` and the SPARK part of `eval_adapter.py` Windows-only.

## Datasets

- **Roboflow space-debris dataset** (11 classes). The manuscript cites
  https://www.kaggle.com/datasets/muhammadzakria2001/space-debris-detection-dataset-for-yolov8 and
  https://universe.roboflow.com/nikkis-workspace-jhwcd/space-debris-mugw2-jrufd-omp3p. The export's own
  README names https://universe.roboflow.com/woah-noah/space-debris-mugw2 (CC BY 4.0).
- **SPARK 2022, stream 1:** https://doi.org/10.5281/zenodo.6599762

## License

MIT (see LICENSE).
