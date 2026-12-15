# PlantMind Vision Service

Provides steel surface defect detection (YOLOv8n), PPE compliance detection (YOLOv8n), and PatchCore-style surface anomaly heatmaps (WideResNet-50-2 patch features + nearest-neighbor scoring).

## Datasets & Licenses

1. **NEU-DET (Real Steel Surface Defect Database, 6 classes — 1,800 images)**
   - **Folder Layout** (`services/vision/data/NEU-DET/`):
     - `train/images/<class>/*.jpg` (`1,440` images; 240/class) + `train/annotations/*.xml` (Pascal VOC)
     - `validation/images/<class>/*.jpg` (`360` images; 60/class) + `validation/annotations/*.xml` (Pascal VOC)
   - **6 Classes**: `0: crazing`, `1: inclusion`, `2: patches`, `3: pitted_surface`, `4: rolled-in_scale`, `5: scratches`
   - **Split**: `train.py` converts Pascal VOC XML to YOLO format (`services/vision/data/neu_det/`) with a seeded (`seed=42`) stratified split: `1,260` train (`210`/class) + `180` val (`30`/class) from `NEU-DET/train`, and `360` held-out test (`60`/class) from `NEU-DET/validation`.
   - **Source**: Northeastern University (Prof. Song Kechen) — `http://faculty.neu.edu.cn/songkechen/zh/zdylm/263270/list/index.htm` (and Kaggle mirrors).
   - **License**: No formal OSI open-source license is declared by the upstream authors; distributed for **academic, educational, and non-commercial research use** with citation to Song Kechen & Yan Yunhui (Northeastern University). Verify terms with the authors before commercial deployment.

2. **PPE Dataset (Synthetic stand-in, unchanged)**
   - Classes: `helmet`, `vest`, `no_helmet`, `no_vest`, `person`
   - Real dataset option: SH17 (`https://github.com/ahmadmughees/SH17dataset`) or Roboflow/Kaggle construction-safety YOLO dataset placed in `services/vision/data/ppe/`.

3. **MVTec AD (`bottle`, `metal_nut` — Synthetic stand-in, unchanged)**
   - **License**: **CC BY-NC-SA 4.0 (Non-Commercial Research Use Only)**
   - Source: `https://www.mvtec.com/company/research/datasets/mvtec-ad`
   - Target path: `services/vision/data/mvtec_ad/{bottle,metal_nut}/{train/good,test/{good,defect}}`

If `services/vision/data/NEU-DET/` is absent, `python -m services.vision.train` automatically falls back to generating a compact synthetic stand-in dataset.
