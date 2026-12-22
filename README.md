# Quantum-Guided Feature Transformation for Cross-Domain Space-Debris Detection

Code accompanying the manuscript *"Quantum-Guided Feature Transformation for Cross-Domain
Space-Debris Detection"* (Y. Gharat, A. Singh, D. Bhat, S. Alphonse, D. Kavitha; School of
Computer Science and Engineering, VIT Chennai), under review at *Scientific Reports*.

The source code provides the implementation of the Quantum-Guided Adaptive Feature Fusion (QGAFF)
framework, including the four-qubit parameterized quantum circuit (PQC) implemented with PennyLane
and the QGAFF-guided channel-attention adapter, together with scripts for feature extraction,
feature-separability evaluation, adapter training and cross-domain model evaluation.

The PQC is simulated with PennyLane `default.qubit` (noiseless state-vector simulation on a
classical computer). No quantum hardware is used.

DOI (all versions, resolves to the latest): [10.5281/zenodo.23325631](https://doi.org/10.5281/zenodo.23325631)

## Repository layout

```
qgaff/
  __init__.py              package exports (QGAFFModel, CenterLoss, SimpleMLP, adapter API)
  qgaff_model.py           QGAFFModel: Linear 256->4, tanh*pi/2 angles, 4-qubit PQC
                           (AngleEmbedding + 2 StronglyEntanglingLayers, 2 x 4 x 3 = 24 weights,
                           Pauli-Z readout), concat [g || q] (260) -> Linear 260->32 -> BatchNorm;
                           CenterLoss
  adapter.py               detector-integrated adapter: forward hook on YOLOv8 layer 8 (GAP, 256-d),
                           32-d embedding z, one channel-attention MLP per Detect input (P3, P4, P5):
                           a_s = sigmoid(W2 ReLU(W1 z + b1) + b2),  F'_s = F_s * (1 + a_s)
                           variants: V1 linear z (control), V2 QGAFF z, V3 zeroed attention (wiring check)
  baselines.py             SimpleMLP baseline (256-128-64-32)
  quantum_circuit.py       standalone QuantumFusionModel (256->4 -> PQC -> classifier)
  qgaff_qgaff_model.py     alternative copy of QGAFFModel (same architecture, not imported by the scripts)
scripts/
  extract_features_roboflow.py   YOLOv8 layer-8 GAP features of Roboflow images -> roboflow_quantum_fusion/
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
spark_yolo/
  csv_to_yolo.py                 converts SPARK-2022 val.csv boxes ([rmin, cmin, rmax, cmax]) to YOLO labels
                                 in spark_yolo/labels_rowcol/
  make_rowcol_dataset.py         image lists so Ultralytics reads the converted labels (used by spark.yaml)
data_cross.yaml                  SPARK-2022 val_subset (11 classes) for cross_domain_eval.py
spark.yaml                       SPARK-2022 with the converted labels
```

Run every script from the repository root, e.g. `python -m scripts.eval_separability`.

## Setup

Developed with Python 3.14.2 on CPU.

```
pip install -r requirements.txt
```

## Data and weights (not included)

| Item | Expected path | Source |
|---|---|---|
| Roboflow Space Debris dataset | `Roboflow Dataset/{train,valid,test}` | https://www.kaggle.com/datasets/muhammadzakria2001/space-debris-detection-dataset-for-yolov8 (CC BY 4.0) |
| SPARK-2022 Stream 1 | `spark-2022-stream-1/` (`labels/val.csv`, `val/val`, `val_subset/images`) | https://doi.org/10.5281/zenodo.6599762 (access on request from the dataset authors) |
| StreaksYoloDataset | — | https://zenodo.org/records/14047944 |
| Trained YOLOv8n detector | `runs/detect/train3/weights/best.pt` | trained on Roboflow train, selected on Roboflow valid |

Feature folders (`roboflow_quantum_fusion/`, `spark_balanced/`) are created by the two
`extract_features_*` scripts. Corrected SPARK labels are created by `spark_yolo/csv_to_yolo.py`.

## Changes in v1.0.3

- This release contains only the PennyLane PQC implementation of QGAFF (the final revised code).
  Earlier experiment scripts were removed from the repository; earlier versions remain available
  under the concept DOI above.
- `qgaff/adapter.py`: restored the missing opening `"""` of the module docstring (the package failed to import).
- `scripts/scripts_eval_image_perturbations.py`: restored two `"\n"` string literals that had been
  split across lines (syntax error).

## License

MIT, see `LICENSE`. If you use this code, please cite it using `CITATION.cff`.
