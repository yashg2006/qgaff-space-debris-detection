"""Train QGAFF adapter variants (V1, V2, or V3) on a frozen YOLOv8 detector."""
import argparse
import json
import time

import numpy as np
import torch
import torch.optim as optim
from ultralytics import YOLO

from qgaff import adapter as A
from scripts.eval_adapter import RUNS, WEIGHTS, roboflow_yaml, val


def _freeze_detector_weights(yolo_wrapper) -> None:
    inner = getattr(yolo_wrapper.model, "model", yolo_wrapper.model)
    for param in inner.parameters():
        param.requires_grad_(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["V1", "V2", "V3"], required=True)
    ap.add_argument("--run", required=True, help="Run folder name under runs/adapter/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    trainer_yolo = YOLO(str(WEIGHTS))
    _freeze_detector_weights(trainer_yolo)

    adapter, _, _ = A.build(trainer_yolo.model, args.variant)
    handles = A.attach(trainer_yolo.model, adapter)

    trainable_params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)

    data_yaml = roboflow_yaml()
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    def on_train_batch_start(_trainer):
        optimizer.zero_grad()

    def on_train_batch_end(trainer):
        adapter.train()
        loss = getattr(trainer, "loss", None)
        if loss is not None and torch.is_tensor(loss) and loss.requires_grad and trainable_params:
            loss.backward()
            optimizer.step()

    def on_train_epoch_end(_trainer):
        scheduler.step()

    trainer_yolo.add_callback("on_train_batch_start", on_train_batch_start)
    trainer_yolo.add_callback("on_train_batch_end", on_train_batch_end)
    trainer_yolo.add_callback("on_train_epoch_end", on_train_epoch_end)

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        _freeze_detector_weights(trainer_yolo)
        for p in trainable_params:
            p.requires_grad_(True)

        trainer_yolo.train(
            data=data_yaml,
            epochs=1,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project=str(run_dir / "_ultralytics"),
            name=f"ep_{epoch}",
            exist_ok=True,
            verbose=False,
            plots=False,
        )

        adapter.eval()
        metrics = val(trainer_yolo, data_yaml, split="val", imgsz=args.imgsz, batch=args.batch, device=args.device)
        score = metrics["mAP50_95"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            torch.save(best_state, run_dir / "best_adapter.pt")

    for h in handles:
        h.remove()

    run_meta = {
        "variant": args.variant,
        "run": args.run,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "trainable_params": int(A.n_trainable(adapter)),
        "best_epoch": int(best_epoch),
        "best_val_mAP50_95": float(best_score),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
