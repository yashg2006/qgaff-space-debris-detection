"""Evaluate a variant once on every benchmark (Ultralytics val, conf 0.001, iou 0.7, imgsz 640).

usage (from the release root):
       python -m scripts.eval_adapter --variant V0
       python -m scripts.eval_adapter --variant V3
       python -m scripts.eval_adapter --variant V2 --run V2_s0          (loads runs/adapter/V2_s0/best_adapter.pt)

Benchmarks: Roboflow test (123) and valid (239); SPARK val_subset (300, corrected labels spark_yolo/labels_rowcol);
Roboflow test with Gaussian noise sigma=0.05, seeds 0/1/2 (built here on first use, one RNG stream per
(seed, image index), saved as PNG). Attention statistics are recorded on the clean test images.
Appends to results/adapter_results.jsonl.

This file also holds the shared helpers used by scripts/train_adapter.py (frozen detector, dataset yaml,
Ultralytics val). They were common_eval.py and, for the SPARK yaml and the noisy test sets, functions of
revision_experiments/robustness_v2/code/{common,crossdomain}.py, copied with the same maths.

Paths are relative to the working directory (the release root); WORK_DIR (env QGAFF_WORK_DIR, default ./work)
holds local copies of the splits, the noisy sets and the SPARK yaml. The SPARK images are linked with a
Windows directory junction (mklink /J), as in the original code.
"""
import argparse, glob, json, os, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np
import torch

from qgaff import adapter as A

WEIGHTS = Path("runs/detect/train3/weights/best.pt")
RUNS = Path("runs/adapter")
RESULTS = Path("results")
WORK_DIR = Path(os.environ.get("QGAFF_WORK_DIR", "work"))
ROBOFLOW = Path("Roboflow Dataset")
SPLITS = {s: ROBOFLOW / s for s in ("train", "valid", "test")}
SPARK_SUBSET_IMG = Path("spark-2022-stream-1/val_subset/images")
ROWCOL_LBL = Path("spark_yolo/labels_rowcol/val")
NAMES = ['cheops', 'debris', 'double_start', 'earth_observation_sat_1', 'lisa_pathfinder', 'proba_2',
         'proba_3_csc', 'proba_3_ocs', 'smart_1', 'soho', 'xmm_newton']
SPARK_IDS = {"debris": 0, "lisa_pathfinder": 1, "soho": 2, "xmm_newton": 3, "cheops": 4, "smart_1": 5,
             "proba_2": 6, "proba_3_csc": 7, "proba_3_ocs": 8, "earth_observation_sat_1": 9, "double_star": 10}
SPARK_NAME = {v: k for k, v in SPARK_IDS.items()}
NOISE_SEEDS = [0, 1, 2]
VAL_KW = dict(imgsz=640, conf=0.001, iou=0.7, batch=16, device="cpu", plots=False, verbose=False)


# ---------------- shared helpers (was common_eval.py) ----------------
def load_frozen():
    from ultralytics import YOLO
    yolo = YOLO(str(WEIGHTS))
    det = yolo.model.float().eval()
    for p in det.parameters():
        p.requires_grad_(False)
    return yolo, det


def local_split(split):
    """One local byte-identical copy of a split (reading from a synced folder is slow)."""
    dst = WORK_DIR / "_src" / split
    if not (dst / ".done").exists():
        for sub in ("images", "labels"):
            shutil.copytree(SPLITS[split] / sub, dst / sub, dirs_exist_ok=True)
        n_i, n_l = len(os.listdir(dst / "images")), len(os.listdir(dst / "labels"))
        assert n_i == len(os.listdir(SPLITS[split] / "images")) and n_l == n_i, (split, n_i, n_l)
        (dst / ".done").write_text("ok")
    return dst


def roboflow_yaml():
    """train / valid / test = local byte-identical copies (local_split)."""
    for s in ("train", "valid", "test"):
        local_split(s)
    y = WORK_DIR / "_adapter_roboflow.yaml"
    y.write_text(f"path: {(WORK_DIR / '_src').absolute().as_posix()}\ntrain: train/images\nval: valid/images\n"
                 f"test: test/images\nnc: {len(NAMES)}\nnames: {NAMES}\n", encoding="utf-8")
    return str(y)


def val(yolo, data, split="val", **kw):
    with tempfile.TemporaryDirectory() as tmp:
        r = yolo.val(data=data, split=split, project=tmp, name="v", exist_ok=True, **{**VAL_KW, **kw})
    p, rc, m50, m = r.box.mean_results()
    return dict(P=float(p), R=float(rc), mAP50=float(m50), mAP50_95=float(m))


def write_yaml(img_dir, path):
    Path(path).write_text(f"path: {Path(img_dir).absolute().as_posix()}\ntrain: images\nval: images\ntest: images\n"
                          f"nc: {len(NAMES)}\nnames: {NAMES}\n", encoding="utf-8")
    return str(path)


# ---------------- Gaussian noise sigma=0.05 test sets (was robustness_v2 common.py) ----------------
def gaussian_noise(img, sigma, rng):
    x = img.astype(np.float32) / 255.0 + rng.normal(0, sigma, img.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def noisy_test_set(seed, sigma=0.05):
    import cv2
    out = WORK_DIR / "test" / f"g005_s{seed}"
    if not (out / ".done").exists():
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        src = local_split("test")
        imgs = sorted(glob.glob(str(src / "images" / "*")))
        for i, p in enumerate(imgs):
            rng = np.random.default_rng([seed, i])
            im = gaussian_noise(cv2.imread(p), sigma, rng)
            # PNG (lossless) so the added noise is not altered by JPEG re-compression
            cv2.imwrite(str(out / "images" / (Path(p).stem + ".png")), im)
            shutil.copyfile(src / "labels" / (Path(p).stem + ".txt"), out / "labels" / (Path(p).stem + ".txt"))
        (out / ".done").write_text("ok")
    return out


# ---------------- SPARK val_subset with corrected labels (was robustness_v2 crossdomain.py) ----------------
def spark_yaml(names):
    import yaml
    root = (WORK_DIR / "_spark_rowcol").absolute()   # absolute(), not resolve(): must not follow the junction
    model_id = {("double_star" if n == "double_start" else n): i for i, n in names.items()}
    assert set(model_id) == set(SPARK_IDS)
    images = sorted(glob.glob(str(SPARK_SUBSET_IMG / "*.jpg")))
    assert len(images) == 300, len(images)
    shutil.rmtree(root / "labels", ignore_errors=True)
    (root / "labels" / "val").mkdir(parents=True)
    (root / "images").mkdir(parents=True, exist_ok=True)
    link = root / "images" / "val"
    if not link.exists():   # junction, so Ultralytics reads the labels written here
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(SPARK_SUBSET_IMG.absolute())], check=True,
                       stdout=subprocess.DEVNULL)
    for im in images:
        b = Path(im).stem
        with open(ROWCOL_LBL / f"{b}.txt") as f, open(root / "labels" / "val" / f"{b}.txt", "w") as g:
            for line in f:
                c, *box = line.split()
                g.write(" ".join([str(model_id[SPARK_NAME[int(c)]])] + box) + "\n")
    (root / "val.txt").write_text("\n".join(str(link / Path(im).name) for im in images) + "\n")
    y = root / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(root), "train": str(root / "val.txt"), "val": str(root / "val.txt"),
                                 "names": dict(names)}))
    return str(y), len(images)


# ---------------- evaluation ----------------
def attention_stats(ad):
    out = []
    for k, chunks in enumerate(ad.stats):
        a = torch.cat(chunks).numpy()                # (n_images, C_s)
        out.append(dict(scale=["P3", "P4", "P5"][k], channels=a.shape[1], n_images=a.shape[0],
                        mean=float(a.mean()), std=float(a.std()), min=float(a.min()), max=float(a.max()),
                        mean_across_image_std=float(a.std(axis=0).mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["V0", "V1", "V2", "V3"], required=True)
    ap.add_argument("--run", default="", help="runs/adapter/<run> holding best_adapter.pt (V1/V2)")
    a = ap.parse_args()
    yolo, det = load_frozen()
    ad = None
    if a.variant != "V0":
        ad, ch, g = A.build(det, a.variant)
        if a.variant in ("V1", "V2"):
            ad.load_state_dict(torch.load(RUNS / a.run / "best_adapter.pt", map_location="cpu"))
        ad.eval(); A.attach(det, ad)
    run_info = json.loads((RUNS / a.run / "run.json").read_text()) if a.run else {}
    rec = dict(variant=a.variant, run=a.run or None, seed=run_info.get("seed"),
               trainable_params=0 if a.variant in ("V0", "V3") else A.n_trainable(ad),
               best_epoch=run_info.get("best_epoch"), train_wall_seconds=run_info.get("wall_seconds"))
    t0 = time.time()
    y = roboflow_yaml()
    if ad is not None:
        ad.record = True
    rec["test"] = val(yolo, y, "test")
    if ad is not None:
        ad.record = False
        rec["attention_test"] = attention_stats(ad)
    rec["valid"] = val(yolo, y, "val")
    rec["spark"] = val(yolo, spark_yaml(det.names)[0], "val")
    noisy = []
    for s in NOISE_SEEDS:
        d = noisy_test_set(s)
        noisy.append(val(yolo, write_yaml(d, WORK_DIR / "test" / f"g005_s{s}.yaml"), "val"))
    rec["test_g005"] = {k: float(np.mean([n[k] for n in noisy])) for k in noisy[0]}
    rec["test_g005_std"] = {k: float(np.std([n[k] for n in noisy], ddof=1)) for k in noisy[0]}
    rec["test_g005_per_seed"] = noisy
    rec["eval_seconds"] = round(time.time() - t0)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "adapter_results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
