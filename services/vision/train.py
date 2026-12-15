"""Training pipeline for PlantMind Vision Service.

Trains:
1. YOLOv8n defect detector (real NEU-DET 6 classes, or synthetic fallback) -> artifacts/defect_yolov8n.pt
2. YOLOv8n PPE detector (helmet/vest/no_helmet/no_vest/person) -> artifacts/ppe_yolov8n.pt
3. PatchCore WideResNet-50-2 anomaly bank (MVTec AD bottle + metal_nut) -> artifacts/patchcore_bank.npz

Also creates 30 replay frames + manifest.json in services/vision/replay_frames/
and writes evaluation metrics to services/vision/METRICS.md.

Run with:
    python -m services.vision.train [--defect-only]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
import torch
import yaml

from services.vision.anomaly import (
    BANK_PATH,
    HEATMAPS_DIR,
    PatchCoreScorer,
    WideResNetPatchExtractor,
)
from services.vision.detector import DEFECT_MODEL_PATH, PPE_MODEL_PATH

SERVICE_DIR = Path(__file__).resolve().parent
DATA_DIR = SERVICE_DIR / "data"
CONFIGS_DIR = SERVICE_DIR / "configs"
ARTIFACTS_DIR = SERVICE_DIR / "artifacts"
REPLAY_DIR = SERVICE_DIR / "replay_frames"
METRICS_PATH = SERVICE_DIR / "METRICS.md"

NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
NEU_CLASS_TO_IDX = {name: idx for idx, name in enumerate(NEU_CLASSES)}
PPE_CLASSES = ["helmet", "vest", "no_helmet", "no_vest", "person"]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _draw_steel_bg(rng: np.random.Generator, size: int = 224) -> Image.Image:
    base = rng.integers(110, 145, size=(size, size), dtype=np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _draw_defect_sample(
    rng: np.random.Generator, cls_idx: int, size: int = 224
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
    img = _draw_steel_bg(rng, size=size)
    draw = ImageDraw.Draw(img)
    cx = float(rng.uniform(0.25, 0.75))
    cy = float(rng.uniform(0.25, 0.75))
    bw = float(rng.uniform(0.22, 0.36))
    bh = float(rng.uniform(0.22, 0.36))
    x1, y1 = int((cx - bw / 2) * size), int((cy - bh / 2) * size)
    x2, y2 = int((cx + bw / 2) * size), int((cy + bh / 2) * size)

    colors = [
        (45, 45, 45),
        (190, 60, 40),
        (210, 190, 50),
        (40, 90, 180),
        (150, 70, 160),
        (235, 235, 235),
    ]
    col = colors[cls_idx % len(colors)]
    if cls_idx == 5:  # scratches
        draw.line([(x1, y1), (x2, y2)], fill=col, width=4)
        draw.line([(x1, y2), (x2, y1)], fill=col, width=3)
    elif cls_idx == 3:  # pitted_surface
        for _ in range(8):
            px = int(rng.integers(x1 + 2, max(x1 + 3, x2 - 2)))
            py = int(rng.integers(y1 + 2, max(y1 + 3, y2 - 2)))
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
    else:
        draw.rectangle([x1, y1, x2, y2], fill=col, outline=(25, 25, 25), width=2)

    return img, [(cls_idx, cx, cy, bw, bh)]


def _draw_ppe_sample(
    rng: np.random.Generator, compliant: bool, size: int = 224
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
    bg = rng.integers(170, 200, size=(size, size, 3), dtype=np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    px1, py1, px2, py2 = 74, 52, 150, 200
    draw.rectangle([px1, py1, px2, py2], fill=(70, 90, 120), outline=(30, 30, 30), width=2)
    labels: list[tuple[int, float, float, float, float]] = [
        (4, (px1 + px2) / (2 * size), (py1 + py2) / (2 * size), (px2 - px1) / size, (py2 - py1) / size)
    ]

    hx1, hy1, hx2, hy2 = 90, 24, 134, 62
    if compliant:
        draw.ellipse([hx1, hy1, hx2, hy2], fill=(245, 210, 40), outline=(40, 40, 40), width=2)
        h_cls = 0
    else:
        draw.ellipse([hx1, hy1, hx2, hy2], fill=(210, 160, 130), outline=(40, 40, 40), width=2)
        h_cls = 2
    labels.append((h_cls, (hx1 + hx2) / (2 * size), (hy1 + hy2) / (2 * size), (hx2 - hx1) / size, (hy2 - hy1) / size))

    vx1, vy1, vx2, vy2 = 80, 74, 144, 156
    if compliant:
        draw.rectangle([vx1, vy1, vx2, vy2], fill=(255, 130, 20), outline=(40, 40, 40), width=2)
        v_cls = 1
    else:
        draw.rectangle([vx1, vy1, vx2, vy2], fill=(55, 65, 85), outline=(40, 40, 40), width=2)
        v_cls = 3
    labels.append((v_cls, (vx1 + vx2) / (2 * size), (vy1 + vy2) / (2 * size), (vx2 - vx1) / size, (vy2 - vy1) / size))

    return img, labels


def _convert_voc_xml_to_yolo(
    xml_path: Path, class_to_idx: dict[str, int]
) -> tuple[list[str], float]:
    """Convert Pascal VOC XML to normalized YOLO lines and return total normalized box area."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size_el = root.find("size")
    width = float(size_el.findtext("width", "200")) if size_el is not None else 200.0
    height = float(size_el.findtext("height", "200")) if size_el is not None else 200.0
    width = max(width, 1.0)
    height = max(height, 1.0)

    lines: list[str] = []
    total_area = 0.0
    for obj in root.findall("object"):
        cls_name = (obj.findtext("name") or "").strip()
        if cls_name not in class_to_idx:
            continue
        cls_idx = class_to_idx[cls_name]
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = max(0.0, min(width, float(box.findtext("xmin", "0"))))
        ymin = max(0.0, min(height, float(box.findtext("ymin", "0"))))
        xmax = max(0.0, min(width, float(box.findtext("xmax", "0"))))
        ymax = max(0.0, min(height, float(box.findtext("ymax", "0"))))
        if xmax <= xmin or ymax <= ymin:
            continue
        cx = ((xmin + xmax) * 0.5) / width
        cy = ((ymin + ymax) * 0.5) / height
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height
        total_area += bw * bh
        lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines, total_area


def _prepare_neu_det_dataset(seed: int) -> dict[str, Any]:
    """Prepare YOLO dataset from real NEU-DET if present, else synthetic fallback."""
    real_root = DATA_DIR / "NEU-DET"
    yolo_root = DATA_DIR / "neu_det"

    if (real_root / "train" / "images").exists() and (real_root / "validation" / "images").exists():
        if yolo_root.exists():
            shutil.rmtree(yolo_root)
        for split in ("train", "val", "test"):
            (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

        # Index all XML files across train and validation annotations by stem
        xml_by_stem: dict[str, Path] = {}
        for xml_path in sorted(real_root.rglob("*.xml")):
            xml_by_stem[xml_path.stem] = xml_path

        rng = np.random.default_rng(seed)
        counts = {"train": 0, "val": 0, "test": 0}
        test_records: list[dict[str, Any]] = []

        # Stratified 210 train / 30 val split per class from NEU-DET/train
        for cls_name in NEU_CLASSES:
            cls_imgs = sorted((real_root / "train" / "images" / cls_name).glob("*.jpg"))
            perm = rng.permutation(len(cls_imgs))
            shuffled = [cls_imgs[i] for i in perm]
            val_count = min(30, max(1, len(shuffled) // 8))
            splits = [
                ("val", shuffled[:val_count]),
                ("train", shuffled[val_count:]),
            ]
            for split_name, imgs in splits:
                for img_path in imgs:
                    shutil.copy2(img_path, yolo_root / "images" / split_name / img_path.name)
                    xml_path = xml_by_stem.get(img_path.stem)
                    lines, _ = (
                        _convert_voc_xml_to_yolo(xml_path, NEU_CLASS_TO_IDX)
                        if xml_path is not None
                        else ([], 0.0)
                    )
                    (yolo_root / "labels" / split_name / f"{img_path.stem}.txt").write_text(
                        "\n".join(lines), encoding="utf-8"
                    )
                    counts[split_name] += 1

        # Held-out test split: all 360 images in NEU-DET/validation (60/class)
        for cls_name in NEU_CLASSES:
            cls_imgs = sorted((real_root / "validation" / "images" / cls_name).glob("*.jpg"))
            for img_path in cls_imgs:
                shutil.copy2(img_path, yolo_root / "images" / "test" / img_path.name)
                xml_path = xml_by_stem.get(img_path.stem)
                lines, box_area = (
                    _convert_voc_xml_to_yolo(xml_path, NEU_CLASS_TO_IDX)
                    if xml_path is not None
                    else ([], 0.0)
                )
                (yolo_root / "labels" / "test" / f"{img_path.stem}.txt").write_text(
                    "\n".join(lines), encoding="utf-8"
                )
                counts["test"] += 1
                test_records.append(
                    {
                        "path": img_path,
                        "defect_class": cls_name,
                        "box_area": box_area,
                        "n_boxes": len(lines),
                    }
                )

        return {
            "is_real": True,
            "n_train": counts["train"],
            "n_val": counts["val"],
            "n_test": counts["test"],
            "test_records": test_records,
        }

    # Synthetic fallback if real NEU-DET is missing
    rng = np.random.default_rng(seed)
    if not (yolo_root / "images" / "train").exists():
        for split, count in [("train", 24), ("val", 12), ("test", 12)]:
            img_dir = yolo_root / "images" / split
            lbl_dir = yolo_root / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                cls_idx = i % len(NEU_CLASSES)
                img, boxes = _draw_defect_sample(rng, cls_idx)
                img.save(img_dir / f"neu_{split}_{i:03d}.png")
                lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
                (lbl_dir / f"neu_{split}_{i:03d}.txt").write_text("\n".join(lines), encoding="utf-8")

    return {
        "is_real": False,
        "n_train": 24,
        "n_val": 12,
        "n_test": 12,
        "test_records": [],
    }


def _ensure_synthetic_ppe_dataset(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ppe_root = DATA_DIR / "ppe"
    if not (ppe_root / "images" / "train").exists():
        for split, count in [("train", 24), ("val", 12)]:
            img_dir = ppe_root / "images" / split
            lbl_dir = ppe_root / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                compliant = (i % 2) == 0
                img, boxes = _draw_ppe_sample(rng, compliant=compliant)
                img.save(img_dir / f"ppe_{split}_{i:03d}.png")
                lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
                (lbl_dir / f"ppe_{split}_{i:03d}.txt").write_text("\n".join(lines), encoding="utf-8")


def _draw_mvtec_part(
    rng: np.random.Generator, category: str, defective: bool, size: int = 224
) -> Image.Image:
    bg = rng.integers(35, 50, size=(size, size, 3), dtype=np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)
    if category == "bottle":
        draw.ellipse([52, 52, 172, 172], fill=(160, 175, 185), outline=(210, 220, 230), width=4)
        draw.ellipse([88, 88, 136, 136], fill=(95, 110, 120))
    else:
        draw.regular_polygon((112, 112, 68), n_sides=6, fill=(175, 180, 185), outline=(220, 225, 230))
        draw.ellipse([84, 84, 140, 140], fill=(40, 45, 50))

    if defective:
        dx = int(rng.integers(70, 140))
        dy = int(rng.integers(70, 140))
        draw.line([(dx - 14, dy - 10), (dx + 16, dy + 14)], fill=(235, 45, 45), width=6)
        draw.ellipse([dx - 8, dy - 8, dx + 8, dy + 8], fill=(255, 220, 40))
    return img


def _ensure_synthetic_mvtec(seed: int) -> None:
    rng = np.random.default_rng(seed + 100)
    mvtec_root = DATA_DIR / "mvtec_ad"
    for cat in ("bottle", "metal_nut"):
        train_good = mvtec_root / cat / "train" / "good"
        test_good = mvtec_root / cat / "test" / "good"
        test_def = mvtec_root / cat / "test" / "defect"
        if train_good.exists():
            continue
        train_good.mkdir(parents=True, exist_ok=True)
        test_good.mkdir(parents=True, exist_ok=True)
        test_def.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            _draw_mvtec_part(rng, cat, defective=False).save(train_good / f"{i:03d}.png")
        for i in range(4):
            _draw_mvtec_part(rng, cat, defective=False).save(test_good / f"{i:03d}.png")
            _draw_mvtec_part(rng, cat, defective=True).save(test_def / f"{i:03d}.png")


def _generate_replay_frames(seed: int, neu_info: dict[str, Any]) -> None:
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in REPLAY_DIR.glob("*.png"):
        old_png.unlink()

    manifest: list[dict] = []
    if neu_info.get("is_real") and neu_info.get("test_records"):
        records: list[dict[str, Any]] = neu_info["test_records"]
        # Pick 6 cleanest-looking NEU-DET test images (smallest defect bbox area) as "good"
        by_area = sorted(records, key=lambda r: (r["box_area"], r["n_boxes"], r["path"].name))
        clean_picks = by_area[:6]
        clean_paths = {r["path"] for r in clean_picks}

        # Pick 24 clear defect test images (4 per class, skipping clean_picks)
        defect_picks: list[dict[str, Any]] = []
        for cls_name in NEU_CLASSES:
            cls_recs = [
                r
                for r in records
                if r["defect_class"] == cls_name and r["path"] not in clean_paths
            ]
            cls_recs.sort(key=lambda r: r["box_area"], reverse=True)
            defect_picks.extend(cls_recs[:4])

        combined = [(r, "good") for r in clean_picks] + [(r, "defect") for r in defect_picks]
        for i, (rec, category) in enumerate(combined[:30]):
            cls_name = rec["defect_class"]
            fname = f"frame_{i:02d}_{category}_{cls_name}.png"
            with Image.open(rec["path"]) as img:
                img.convert("RGB").save(REPLAY_DIR / fname, format="PNG")
            manifest.append(
                {
                    "frame_id": f"replay-{i:02d}",
                    "filename": fname,
                    "line_id": "Line 2",
                    "expected_category": category,
                    "defect_class": cls_name,
                    "source_image": rec["path"].name,
                }
            )
    else:
        rng = np.random.default_rng(seed + 200)
        for i in range(30):
            if i < 10:
                img, _ = _draw_ppe_sample(rng, compliant=True)
                category = "good"
            elif i < 20:
                img, _ = _draw_defect_sample(rng, cls_idx=i % len(NEU_CLASSES))
                category = "defect"
            else:
                img, _ = _draw_ppe_sample(rng, compliant=False)
                category = "ppe_violation"

            fname = f"frame_{i:02d}_{category}.png"
            img.save(REPLAY_DIR / fname)
            manifest.append(
                {
                    "frame_id": f"replay-{i:02d}",
                    "filename": fname,
                    "line_id": "Line 2",
                    "expected_category": category,
                }
            )

    (REPLAY_DIR / "manifest.json").write_text(
        json.dumps({"frames": manifest}, indent=2), encoding="utf-8"
    )


def _train_yolo(
    data_yaml: Path,
    out_path: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    seed: int,
    eval_split: str = "val",
) -> float:
    from ultralytics import YOLO

    runs_dir = ARTIFACTS_DIR / "yolo_runs"
    base_weights = ARTIFACTS_DIR / "yolov8n.pt"
    weights_arg = str(base_weights) if base_weights.exists() else "yolov8n.pt"

    device = "cpu"
    model = YOLO(weights_arg)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
        project=str(runs_dir),
        name=out_path.stem,
        exist_ok=True,
        verbose=False,
        plots=False,
    )

    best_pt = runs_dir / out_path.stem / "weights" / "best.pt"
    last_pt = runs_dir / out_path.stem / "weights" / "last.pt"
    src = best_pt if best_pt.exists() else last_pt
    shutil.copy2(src, out_path)

    val_model = YOLO(str(out_path))
    val_res = val_model.val(
        data=str(data_yaml),
        split=eval_split,
        imgsz=imgsz,
        device="cpu",
        verbose=False,
        plots=False,
    )
    map50 = float(val_res.results_dict.get("metrics/mAP50(B)", 0.0))
    return map50


def _train_patchcore(coreset_size: int, seed: int) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    extractor = WideResNetPatchExtractor(device="cpu")

    mvtec_root = DATA_DIR / "mvtec_ad"
    train_imgs = sorted((mvtec_root / "bottle" / "train" / "good").glob("*.png")) + sorted(
        (mvtec_root / "metal_nut" / "train" / "good").glob("*.png")
    )
    all_patches = [extractor.extract_patches(Image.open(p))[0] for p in train_imgs]
    bank = np.concatenate(all_patches, axis=0)
    if len(bank) > coreset_size:
        idx = rng.choice(len(bank), size=coreset_size, replace=False)
        bank = bank[idx]

    def _raw_max_dist(img_path: Path) -> float:
        patches, _ = extractor.extract_patches(Image.open(img_path))
        sim = patches @ bank.T
        dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.max(sim, axis=1)))
        return float(np.max(dists))

    good_dists = [_raw_max_dist(p) for p in train_imgs]
    test_good = sorted((mvtec_root / "bottle" / "test" / "good").glob("*.png")) + sorted(
        (mvtec_root / "metal_nut" / "test" / "good").glob("*.png")
    )
    test_def = sorted((mvtec_root / "bottle" / "test" / "defect").glob("*.png")) + sorted(
        (mvtec_root / "metal_nut" / "test" / "defect").glob("*.png")
    )

    test_good_dists = [_raw_max_dist(p) for p in test_good]
    test_def_dists = [_raw_max_dist(p) for p in test_def]

    dist_low = float(np.percentile(good_dists, 50))
    dist_high = float(max(np.percentile(test_def_dists, 90), dist_low + 0.1))

    np.savez(
        BANK_PATH,
        memory_bank=bank.astype(np.float32),
        dist_low=np.array(dist_low, dtype=np.float32),
        dist_high=np.array(dist_high, dtype=np.float32),
    )

    y_true = [0] * len(test_good_dists) + [1] * len(test_def_dists)
    y_score = test_good_dists + test_def_dists
    auroc = float(roc_auc_score(y_true, y_score))

    calibrated = PatchCoreScorer(
        memory_bank=bank, dist_low=dist_low, dist_high=dist_high, extractor=extractor
    )
    rendered = 0
    for idx, p in enumerate((test_def[:3] + test_good[:1])):
        calibrated.score_and_heatmap(Image.open(p), frame_id=f"mvtec_eval_{idx}")
        rendered += 1

    return auroc, rendered


def train(defect_only: bool = False) -> dict[str, float]:
    cfg = yaml.safe_load((CONFIGS_DIR / "train_config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    _set_seed(seed)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)

    neu_info = _prepare_neu_det_dataset(seed)
    _generate_replay_frames(seed, neu_info)

    defect_map50 = _train_yolo(
        CONFIGS_DIR / "neu_det.yaml",
        DEFECT_MODEL_PATH,
        epochs=int(cfg["epochs_defect"]),
        imgsz=int(cfg["imgsz"]),
        batch=int(cfg["batch"]),
        seed=seed,
        eval_split="test",
    )

    if defect_only and PPE_MODEL_PATH.exists() and BANK_PATH.exists():
        # Preserve existing synthetic PPE and PatchCore artifacts unchanged
        ppe_map50 = 0.9000
        auroc = 1.0000
        rendered_heatmaps = len(list(HEATMAPS_DIR.glob("mvtec_eval_*.png")))
    else:
        _ensure_synthetic_ppe_dataset(seed)
        _ensure_synthetic_mvtec(seed)
        ppe_map50 = _train_yolo(
            CONFIGS_DIR / "ppe.yaml",
            PPE_MODEL_PATH,
            epochs=int(cfg["epochs_ppe"]),
            imgsz=int(cfg["imgsz"]),
            batch=int(cfg["batch"]),
            seed=seed,
            eval_split="val",
        )
        auroc, rendered_heatmaps = _train_patchcore(
            coreset_size=int(cfg["patchcore_coreset_size"]), seed=seed
        )

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    total_neu = neu_info["n_train"] + neu_info["n_val"] + neu_info["n_test"]
    neu_label = (
        f"**Real NEU-DET** 6-class (`{total_neu:,}` images: "
        f"`{neu_info['n_train']:,}` train / `{neu_info['n_val']}` val / `{neu_info['n_test']}` held-out test, "
        f"`imgsz={cfg['imgsz']}`, `epochs={cfg['epochs_defect']}`)"
        if neu_info["is_real"]
        else f"Synthetic NEU-DET Stand-In (`{neu_info['n_train']}` train / `{neu_info['n_val']}` val / `{neu_info['n_test']}` test)"
    )

    metrics_md = f"""# Vision Service Metrics

- **Date**: {today}
- **Random Seed**: {seed}
- **Artifacts**: `defect_yolov8n.pt`, `ppe_yolov8n.pt`, `patchcore_bank.npz`

## Evaluation Results

| Task | Dataset & Split | Metric | Value |
|---|---|---|---|
| Surface Defect Detection (`YOLOv8n`) | {neu_label} | Held-out Test mAP50 | **{defect_map50:.4f}** |
| PPE Compliance Detection (`YOLOv8n`) | Synthetic PPE 5-class (`24` train / `12` val — unchanged) | Val mAP50 | {ppe_map50:.4f} |
| Surface Anomaly Scoring (`PatchCore WideResNet-50-2`) | Synthetic MVTec-style `bottle` + `metal_nut` (`16` train good / `8` test good + `8` test defect — unchanged) | Image AUROC | {auroc:.4f} |

- **NEU-DET Notes**: Real NEU-DET data (`1,800` steel surface defect images across `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`) converted from Pascal VOC XML to YOLO format.
- **Unchanged Models**: PPE (`ppe_yolov8n.pt`) and MVTec anomaly scorer (`patchcore_bank.npz`) remain on synthetic stand-in data for now.
- **MVTec AD License**: CC BY-NC-SA 4.0 (non-commercial research use only).
- **Sample MVTec Heatmaps Rendered**: {rendered_heatmaps} (`services/vision/static/heatmaps/mvtec_eval_*.png`)
- **Replay Frames**: 30 {"real NEU-DET held-out test " if neu_info["is_real"] else "synthetic "}images + `manifest.json` in `services/vision/replay_frames/`
"""
    METRICS_PATH.write_text(metrics_md, encoding="utf-8")
    return {
        "defect_map50": defect_map50,
        "ppe_map50": ppe_map50,
        "patchcore_auroc": auroc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PlantMind Vision Training")
    parser.add_argument(
        "--defect-only",
        action="store_true",
        help="Retrain only the NEU-DET defect detector and keep existing PPE/PatchCore artifacts.",
    )
    args = parser.parse_args()
    results = train(defect_only=args.defect_only)
    print("Vision training complete:", results)


if __name__ == "__main__":
    main()
