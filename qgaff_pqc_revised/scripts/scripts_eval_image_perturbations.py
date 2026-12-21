"""Multi-seed test-time image-level perturbation evaluation using the 4-qubit PQC QGAFF adapter."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qgaff import adapter as A
from scripts.eval_adapter import RESULTS, RUNS, WEIGHTS, load_frozen, spark_yaml, val

CONDITIONS = [
    ("gaussian_noise_0.05", "gaussian_noise", 0.05),
    ("gaussian_noise_0.15", "gaussian_noise", 0.15),
    ("gaussian_blur_1", "gaussian_blur", 1.0),
    ("brightness_m20", "brightness_mult", 0.80),
    ("brightness_p30_glare", "brightness_glare_mult", 1.30),
    ("brightness_p60", "brightness_mult", 1.60),
    ("contrast_0.5", "contrast", 0.5),
    ("contrast_1.5", "contrast", 1.5),
]


def load_trained_adapter_weights(adapter: A.QGAFFAdapter, run_dir: Path) -> dict:
    ckpt_candidates = [
        run_dir / "best_adapter.pt",
        run_dir / "adapter.pt",
        run_dir / "checkpoints" / "best_adapter.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in {run_dir}. Searched: {[str(p) for p in ckpt_candidates]}")

    raw_state = torch.load(ckpt_path, map_location="cpu")
    state_dict = raw_state["state_dict"] if isinstance(raw_state, dict) and "state_dict" in raw_state else raw_state
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format at {ckpt_path}")

    missing, unexpected = adapter.load_state_dict(state_dict, strict=False)
    return {
        "checkpoint_path": str(ckpt_path),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }


def apply_condition(img_bgr: np.ndarray, cond_fn_type: str, param: float, rng: np.random.Generator) -> np.ndarray:
    img_f = img_bgr.astype(np.float32) / 255.0

    if cond_fn_type == "gaussian_noise":
        noise = rng.normal(0.0, float(param), size=img_f.shape).astype(np.float32)
        out = np.clip(img_f + noise, 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)

    if cond_fn_type == "gaussian_blur":
        sigma = float(param)
        ksize = max(3, int(2 * round(2.0 * sigma) + 1))
        if ksize % 2 == 0:
            ksize += 1
        return cv2.GaussianBlur(img_bgr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    if cond_fn_type == "brightness_mult":
        out = np.clip(img_f * float(param), 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)

    if cond_fn_type == "brightness_glare_mult":
        bright = np.clip(img_f * float(param), 0.0, 1.0)
        highlights = np.clip((bright - 0.75) / 0.25, 0.0, 1.0)
        glare_mask = cv2.GaussianBlur(highlights, (0, 0), sigmaX=12.0, sigmaY=12.0)
        out = np.clip(bright + 0.35 * glare_mask, 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)

    if cond_fn_type == "contrast":
        mean_val = img_f.mean(axis=(0, 1), keepdims=True)
        out = np.clip((img_f - mean_val) * float(param) + mean_val, 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)

    raise ValueError(f"Unsupported condition type: {cond_fn_type}")


def create_perturbed_spark_dataset(src_images_dir: Path, src_labels_dir: Path, dst_root: Path,
                                  cond_fn_type: str, param: float, seed: int, names_map: dict) -> dict:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_imgs = dst_root / "images" / "test"
    dst_lbls = dst_root / "labels" / "test"
    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_lbls.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    img_files = [p for p in sorted(src_images_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]

    n_source_images = len(img_files)
    n_labels_found = 0
    n_perturbed_saved = 0
    missing_label_stems = []

    for img_path in img_files:
        lbl_path = src_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            n_labels_found += 1
        else:
            missing_label_stems.append(img_path.stem)

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        pert = apply_condition(img, cond_fn_type, param, rng)
        out_img = dst_imgs / img_path.name
        if cv2.imwrite(str(out_img), pert):
            n_perturbed_saved += 1

        if lbl_path.exists():
            os.symlink(lbl_path.resolve(), dst_lbls / lbl_path.name)

    yaml_lines = [
        f"path: {dst_root.resolve()}",
        "test: images/test",
        "val: images/test",
        f"nc: {len(names_map) if names_map else 11}",
    ]
    if names_map:
        yaml_lines.append("names:")
        for idx, cname in names_map.items():
            yaml_lines.append(f"  {idx}: {cname}")

    yaml_path = dst_root / "perturbed_spark_test.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {
        "yaml_path": yaml_path,
        "pert_imgs_dir": dst_imgs,
        "lbl_dir": dst_lbls,
        "completeness": {
            "n_source_images": n_source_images,
            "n_label_files_found": n_labels_found,
            "n_perturbed_images_saved": n_perturbed_saved,
            "n_missing_labels": len(missing_label_stems),
            "missing_label_stems": missing_label_stems[:25],
        },
    }


def resolve_spark_test_dirs(det_names):
    sp_yaml, _ = spark_yaml(det_names)
    lines = Path(sp_yaml).read_text(encoding="utf-8").splitlines()
    kv = {}
    for line in lines:
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
    base = Path(kv.get("path", "."))
    test_rel = kv.get("test")
    if test_rel:
        img_dir = (base / test_rel) if not Path(test_rel).is_absolute() else Path(test_rel)
    else:
        val_rel = kv.get("val", "images/val")
        candidate = (base / val_rel) if not Path(val_rel).is_absolute() else Path(val_rel)
        test_candidate = Path(str(candidate).replace("val", "test"))
        img_dir = test_candidate if test_candidate.exists() else candidate

    lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
    if not lbl_dir.exists() and (img_dir.parent / "labels").exists():
        lbl_dir = img_dir.parent / "labels"

    names_map = dict(det_names) if isinstance(det_names, dict) else {}
    return img_dir, lbl_dir, names_map


def _box_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    if len(box_a) == 0 or len(box_b) == 0:
        return np.zeros((len(box_a), len(box_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = box_a[:, 0:1], box_a[:, 1:2], box_a[:, 2:3], box_a[:, 3:4]
    bx1, by1, bx2, by2 = box_b[:, 0][None, :], box_b[:, 1][None, :], box_b[:, 2][None, :], box_b[:, 3][None, :]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(area_a + area_b - inter, 1e-12)
    return inter / union


def _extract_z32(adapter: A.QGAFFAdapter) -> torch.Tensor | None:
    if adapter._gap is None:
        return None
    with torch.no_grad():
        if hasattr(adapter.z, "qgaff"):
            emb, _ = adapter.z.qgaff(adapter._gap)
            return F.normalize(emb, p=2, dim=1)
        return adapter.z(adapter._gap)


def compute_localization_recall_and_feature_sim(yolo, adapter: A.QGAFFAdapter,
                                                clean_img_dir: Path, pert_img_dir: Path,
                                                lbl_dir: Path, imgsz: int, device: str,
                                                iou_thresh: float = 0.5) -> dict:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    pert_files = [p for p in sorted(pert_img_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]

    total_gt = 0
    matched_gt = 0
    cos_sims = []
    n_evaluated = 0

    for p_path in pert_files:
        c_path = clean_img_dir / p_path.name
        if not c_path.exists():
            continue
        n_evaluated += 1

        yolo.predict(source=str(c_path), imgsz=imgsz, device=device, verbose=False)
        z_clean = _extract_z32(adapter)

        preds = yolo.predict(source=str(p_path), imgsz=imgsz, device=device, verbose=False)
        z_pert = _extract_z32(adapter)

        if z_clean is not None and z_pert is not None:
            n_min = min(z_clean.shape[0], z_pert.shape[0])
            if n_min > 0:
                cos_sims.append(float(F.cosine_similarity(z_clean[:n_min], z_pert[:n_min], dim=1).mean().item()))

        lbl_file = lbl_dir / f"{p_path.stem}.txt"
        gt_boxes = []
        if lbl_file.exists():
            img_h, img_w = cv2.imread(str(p_path)).shape[:2]
            for line in lbl_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, cx, cy, bw, bh = map(float, parts[:5])
                    x1 = (cx - bw / 2.0) * img_w
                    y1 = (cy - bh / 2.0) * img_h
                    x2 = (cx + bw / 2.0) * img_w
                    y2 = (cy + bh / 2.0) * img_h
                    gt_boxes.append([x1, y1, x2, y2])
        gt_arr = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4), dtype=np.float32)

        pred_boxes = []
        if preds and len(preds) > 0 and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            pred_boxes = preds[0].boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        pred_arr = np.array(pred_boxes, dtype=np.float32) if len(pred_boxes) > 0 else np.zeros((0, 4), dtype=np.float32)

        if len(gt_arr) > 0:
            total_gt += len(gt_arr)
            if len(pred_arr) > 0:
                ious = _box_iou_xyxy(gt_arr, pred_arr)
                max_ious = ious.max(axis=1)
                matched_gt += int((max_ious >= iou_thresh).sum())

    loc_recall = float(matched_gt / total_gt) if total_gt > 0 else 0.0
    feat_cos_sim = float(np.mean(cos_sims)) if cos_sims else 0.0
    return {
        "loc_recall": loc_recall,
        "feat_cos_sim": feat_cos_sim,
        "n_images_evaluated": n_evaluated,
        "total_gt_boxes": total_gt,
        "matched_gt_boxes": matched_gt,
    }


def summarize(runs, key):
    vals = np.array([r[key] for r in runs], dtype=np.float64)
    return {
        "n_runs": int(len(vals)),
        "mean": round(float(vals.mean()), 4),
        "std": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
        "values": [round(float(v), 4) for v in vals],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Trained adapter run folder under runs/adapter/")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 7, 42])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    t0 = time.time()
    _, det_ref = load_frozen()
    run_dir = RUNS / args.run
    meta_path = run_dir / "run.json"
    variant = json.loads(meta_path.read_text(encoding="utf-8"))["variant"] if meta_path.exists() else "V2"

    yolo = YOLO(str(WEIGHTS))
    inner_det = getattr(yolo.model, "model", yolo.model)
    for p in inner_det.parameters():
        p.requires_grad_(False)

    adapter, channels, gap_dim = A.build(inner_det, variant)
    weight_info = load_trained_adapter_weights(adapter, run_dir)
    adapter = adapter.to(next(inner_det.parameters()).device).eval()
    for p in adapter.parameters():
        p.requires_grad_(False)

    handles = A.attach(inner_det, adapter)
    clean_imgs, src_lbls, names_map = resolve_spark_test_dirs(getattr(inner_det, "names", getattr(det_ref, "names", {})))
    temp_root = RUNS / "_spark_test_perturbations_tmp" / args.run

    report = {
        "table": "Table 20",
        "target_partition": "SPARK-2022 test",
        "architecture": {
            "variant": variant,
            "gap_dim": gap_dim,
            "qGAFF_embedding_dim": 32,
            "pqc_qubits": 4,
            "pqc_layers": 2,
            "pqc_trainable_params": 24,
            "scale_channels": channels,
            "residual_refinement": "F'_s = F_s * (1 + a_s) with sigmoid a_s",
            "weight_loading": weight_info,
        },
        "run": args.run,
        "seeds": args.seeds,
        "n_repetitions": len(args.seeds),
        "conditions": {},
    }

    for cond_name, cond_fn_type, param in CONDITIONS:
        seed_runs = []
        completeness_records = []
        for s in args.seeds:
            p_dir = temp_root / f"{cond_name}_s{s}"
            ds_info = create_perturbed_spark_dataset(
                clean_imgs, src_lbls, p_dir, cond_fn_type, param, s, names_map
            )
            completeness_records.append({"seed": s, **ds_info["completeness"]})

            det_res = val(
                yolo, str(ds_info["yaml_path"]), split="test", imgsz=args.imgsz, batch=args.batch, device=args.device
            )
            extra = compute_localization_recall_and_feature_sim(
                yolo, adapter, clean_imgs, ds_info["pert_imgs_dir"], ds_info["lbl_dir"], args.imgsz, args.device
            )
            seed_runs.append({
                "seed": s,
                "mAP50": float(det_res["mAP50"]),
                "P": float(det_res["P"]),
                "R": float(det_res["R"]),
                "loc_recall": float(extra["loc_recall"]),
                "feat_cos_sim": float(extra["feat_cos_sim"]),
                "n_images_evaluated": int(extra["n_images_evaluated"]),
                "total_gt_boxes": int(extra["total_gt_boxes"]),
                "matched_gt_boxes": int(extra["matched_gt_boxes"]),
            })

        report["conditions"][cond_name] = {
            "perturbation_type": cond_fn_type,
            "parameter": param,
            "completeness_by_seed": completeness_records,
            "runs": seed_runs,
            "summary": {
                k: summarize(seed_runs, k)
                for k in ("mAP50", "P", "R", "loc_recall", "feat_cos_sim")
            },
        }

    for h in handles:
        h.remove()

    if not args.keep_temp and temp_root.exists():
        shutil.rmtree(temp_root, ignore_errors=True)

    report["wall_seconds"] = round(time.time() - t0, 2)
    RESULTS.mkdir(exist_ok=True)
    out_file = RESULTS / f"image_perturbations_{args.run}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
