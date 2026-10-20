"""Train the Eq. 15-17 adapter on the Roboflow train split with the detector frozen.

usage (from the release root):
       python -m scripts.train_adapter --variant V2 --epochs 1 --seed 0 --name V2_timing     (timing run)
       python -m scripts.train_adapter --variant V2 --epochs 10 --seed 0 --name V2_s0

Settings: imgsz 640, batch 8 (last incomplete batch dropped: 2105 = 263*8 + 1), AdamW lr 1e-3 (PyTorch defaults otherwise: betas 0.9/0.999, weight decay 0.01),
constant learning rate, gradient-norm clip 10 (as Ultralytics), seed as given. Ultralytics default training
augmentation via build_yolo_dataset (hsv, translate, scale, fliplr, mosaic); mosaic is switched off for the last
close_mosaic=10 epochs exactly as the Ultralytics trainer does, i.e. for the whole run when epochs <= 10.
Loss: Ultralytics v8DetectionLoss (box 7.5, cls 0.5, dfl 1.5). The detector stays in eval mode (frozen BN statistics);
only the adapter (and its z-branch) trains. After every epoch: Ultralytics val on the VALID split; the adapter with
the best valid mAP50-95 is kept. The test split is not used here.
Outputs: runs/adapter/<name>/{best_adapter.pt, last_adapter.pt, results.csv, run.json}
"""
import argparse, csv, json, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from qgaff import adapter as A
from scripts import eval_adapter as CE                 # shared helpers: frozen detector, dataset yaml, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["V1", "V2"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = CE.RUNS / a.name
    out.mkdir(parents=True, exist_ok=False)

    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.data.build import build_yolo_dataset, seed_worker
    from ultralytics.data.utils import check_det_dataset

    yolo, det = CE.load_frozen()
    adapter, channels, gap_dim = A.build(det, a.variant)
    hooks = A.attach(det, adapter)
    # Ultralytics val fuses Conv+BN inside torch.inference_mode, which would leave the training model with
    # inference tensors. Validate on a second frozen copy of the detector that shares the same adapter.
    yolo_val, det_val = CE.load_frozen()
    hooks += A.attach(det_val, adapter)
    det.args = get_cfg(DEFAULT_CFG)                       # loss gains box/cls/dfl (Ultralytics defaults)
    criterion = det.init_criterion()

    cfg = get_cfg(DEFAULT_CFG, dict(imgsz=640, batch=a.batch, seed=a.seed, workers=a.workers))
    data = check_det_dataset(CE.roboflow_yaml())
    ds = build_yolo_dataset(cfg, data["train"], a.batch, data, mode="train", stride=32)
    g = torch.Generator(); g.manual_seed(a.seed)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=ds.collate_fn,
                        generator=g, worker_init_fn=seed_worker, drop_last=True)   # 2105 = 263*8 + 1: a 1-image batch breaks BatchNorm in the z-branch

    params = [p for p in adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    run = dict(variant=a.variant, seed=a.seed, epochs=a.epochs, batch=a.batch, lr=a.lr, optimizer="AdamW (torch defaults)",
               channels=channels, gap_dim=gap_dim, trainable_params=A.n_trainable(adapter),
               qgaff_pretrained=False, qgaff_note="no trained Roboflow QGAFF weights exist; QGAFF trained jointly",
               n_train_images=len(ds), close_mosaic=cfg.close_mosaic)
    print(json.dumps(run), flush=True)

    best, rows, t_all, closed = -1.0, [], time.time(), False
    for ep in range(a.epochs):
        if ep >= a.epochs - cfg.close_mosaic and not closed:
            ds.close_mosaic(hyp=cfg); closed = True        # same rule as the Ultralytics trainer
            print("mosaic closed at epoch", ep + 1, flush=True)
        adapter.train()
        t0, tot, nb = time.time(), torch.zeros(3), 0
        for i, batch in enumerate(loader):
            img = batch["img"].float() / 255
            preds = det(img)                               # detector frozen, in eval mode; adapter in train mode
            loss, items = criterion(preds, batch)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            opt.step()
            tot += items.detach(); nb += 1
            if i % 20 == 0:
                el = time.time() - t0
                print(f"ep {ep+1}/{a.epochs} it {i+1}/{len(loader)} loss(box,cls,dfl)={[round(float(v),4) for v in tot/nb]} "
                      f"{el/(i+1):.2f}s/it eta {el/(i+1)*(len(loader)-i-1)/60:.1f} min", flush=True)
        t_train = time.time() - t0
        adapter.eval()
        t1 = time.time()
        m = CE.val(yolo_val, CE.roboflow_yaml(), split="val")
        t_val = time.time() - t1
        row = dict(epoch=ep + 1, loss_box=float(tot[0] / nb), loss_cls=float(tot[1] / nb), loss_dfl=float(tot[2] / nb),
                   **{f"valid_{k}": v for k, v in m.items()}, train_s=round(t_train), val_s=round(t_val))
        rows.append(row)
        print("EPOCH", json.dumps(row), flush=True)
        torch.save(adapter.state_dict(), out / "last_adapter.pt")
        if m["mAP50_95"] > best:
            best = m["mAP50_95"]; torch.save(adapter.state_dict(), out / "best_adapter.pt")
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    run.update(best_epoch=max(rows, key=lambda r: r["valid_mAP50_95"])["epoch"], best_valid_mAP50_95=best,
               wall_seconds=round(time.time() - t_all))
    (out / "run.json").write_text(json.dumps(run, indent=1))
    print("DONE", json.dumps(run), flush=True)
    for h in hooks: h.remove()


if __name__ == "__main__":
    main()
