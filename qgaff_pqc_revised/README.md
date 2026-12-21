# QGAFF: Quantum-Guided Adaptive Feature Fusion for space-debris detection (code)

Code accompanying the manuscript *"Quantum-Guided Feature Transformation for Cross-Domain Space-Debris Detection"*
(Y. Gharat, A. Singh, D. Bhat, S. Alphonse, D. Kavitha; Vellore Institute of Technology, Chennai), under review.

The quantum circuit is simulated with PennyLane `default.qubit` (noiseless state-vector simulation on a classical
computer). No quantum hardware is used.

## Contents

```
qgaff/
  __init__.py              package exports (QGAFFModel, CenterLoss, SimpleMLP, adapter API)
  qgaff_model.py           QGAFFModel: Linear 256->4, tanh*pi/2 angles, 4-qubit PQC
                           (AngleEmbedding + 2 StronglyEntanglingLayers, 2x4x3 = 24 weights, Pauli-Z readout),
                           concat [g || q] (260) -> Linear 260->32 -> BatchNorm; CenterLoss
  adapter.py               detector-integrated adapter: forward hook on YOLOv8 layer 8 (GAP, 256-d),
                           32-d embedding z, one channel-attention MLP per Detect input (P3, P4, P5):
                           a_s = sigmoid(W2 ReLU(W1 z + b1) + b2),  F'_s = F_s * (1 + a_s)
                           variants: V1 linear z (control), V2 QGAFF z, V3 zeroed attention (wiring check)
  baselines.py             SimpleMLP baseline (256-128-64-32)
  quantum_circuit.py       standalone QuantumFusionModel (256->4 -> PQC -> classifier); imported lazily
  qgaff_qgaff_model.py     alternative copy of QGAFFModel (same architecture, not imported by the scripts)
scripts/
  extract_features_roboflow.py   layer-8 GAP features of Roboflow images -> roboflow_quantum_fusion/
  extract_features_spark.py      class-balanced SPARK-2022 val subset (70 per class, 770 images, seed 42,
                                 ground-truth labels from val.csv) -> spark_balanced/
  eval_separability.py           raw features vs SimpleMLP vs QGAFFModel on spark_balanced: one stratified
                                 70/30 split of the SPARK subset (539 train / 231 test, random_state 42);
                                 models trained on the train part, metrics on the test part; seeds 0, 7, 42
  ablationstudy.py               PQC vs parameter-matched classical 4-d branch, with/without Center Loss and L2;
                                 trained on roboflow_quantum_fusion, evaluated on spark_balanced; seeds 0, 7, 42
  scripts_train_adapter.py       trains adapter variant V1/V2/V3 on Roboflow with the frozen detector
                                 (defaults: 30 epochs, batch 8, imgsz 1024, AdamW lr 1e-3, cosine schedule)
  eval_adapter.py                evaluates V0 (no adapter) / V1 / V2 / V3 with Ultralytics val
                                 (conf 0.001, IoU 0.7, imgsz 640) on Roboflow test/valid, a 300-image SPARK
                                 val subset with corrected labels, and Gaussian-noise copies of Roboflow test
  scripts_eval_image_perturbations.py  test-time image perturbations (noise, blur, brightness, contrast)
                                 on SPARK images with a trained adapter
  cross_domain_eval.py           Ultralytics val of the base detector on data_cross.yaml at conf 0.25
  adapter.py, qgaff_model.py     copies of the package modules (not imported by the other scripts)
```

Run every script from the release root, e.g. `python -m scripts.eval_separability`.

## Setup

Developed with Python 3.14.2 on CPU (versions below as used for the experiments).

```
pip install -r requirements.txt
```

## Data and weights (not included)

| Item | Expected path | Source |
|---|---|---|
| Roboflow Space Debris dataset | `Roboflow Dataset/{train,valid,test}` | https://www.kaggle.com/datasets/muhammadzakria2001/space-debris-detection-dataset-for-yolov8 (CC BY 4.0) |
| SPARK-2022 Stream 1 | `spark-2022-stream-1/` (`labels/val.csv`, `val/val`, `val_subset/images`) | https://doi.org/10.5281/zenodo.6599762 (access on request from the dataset authors) |
| Corrected SPARK labels for the 300-image subset | `spark_yolo/labels_rowcol/val` | derived from SPARK val.csv |
| StreaksYoloDataset | `data_cross.yaml` | https://zenodo.org/records/14047944 |
| Trained YOLOv8n detector | `runs/detect/train3/weights/best.pt` | trained on Roboflow train, selected on Roboflow valid |

Feature folders (`roboflow_quantum_fusion/`, `spark_balanced/`) are created by the two `extract_features_*` scripts.

## Changes in this release

- `qgaff/adapter.py`: restored the missing opening `"""` of the module docstring (the package failed to import).
- `scripts/scripts_eval_image_perturbations.py`: restored two `"\n"` string literals that had been split
  across lines (syntax error).
- No change to any model, training or evaluation logic.
