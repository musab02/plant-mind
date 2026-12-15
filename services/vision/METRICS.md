# Vision Service Metrics

- **Date**: 2026-12-14
- **Random Seed**: 42
- **Artifacts**: `defect_yolov8n.pt`, `ppe_yolov8n.pt`, `patchcore_bank.npz`

## Evaluation Results

| Task | Dataset & Split | Metric | Value |
|---|---|---|---|
| Surface Defect Detection (`YOLOv8n`) | **Real NEU-DET** 6-class (`1,800` images: `1,260` train / `180` val / `360` held-out test, `imgsz=224`, `epochs=8`) | Held-out Test mAP50 | **0.6626** |
| PPE Compliance Detection (`YOLOv8n`) | Synthetic PPE 5-class (`24` train / `12` val — unchanged) | Val mAP50 | 0.9000 |
| Surface Anomaly Scoring (`PatchCore WideResNet-50-2`) | Synthetic MVTec-style `bottle` + `metal_nut` (`16` train good / `8` test good + `8` test defect — unchanged) | Image AUROC | 1.0000 |

- **NEU-DET Notes**: Real NEU-DET data (`1,800` steel surface defect images across `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`) converted from Pascal VOC XML to YOLO format.
- **Unchanged Models**: PPE (`ppe_yolov8n.pt`) and MVTec anomaly scorer (`patchcore_bank.npz`) remain on synthetic stand-in data for now.
- **MVTec AD License**: CC BY-NC-SA 4.0 (non-commercial research use only).
- **Sample MVTec Heatmaps Rendered**: 4 (`services/vision/static/heatmaps/mvtec_eval_*.png`)
- **Replay Frames**: 30 real NEU-DET held-out test images + `manifest.json` in `services/vision/replay_frames/`
