"""Dataset metadata and download helper for PlantMind.

By default, prints source URLs, licenses, expected sizes, and manual
instructions without downloading anything. Pass --yes to enable automatic
downloads for datasets that support it (none of the large datasets are
downloaded without explicit confirmation).
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    name: str
    url: str
    license_name: str
    expected_size: str
    target_dir: Path
    auto_download_url: str = ""
    manual_note: str = ""


DATASETS: dict[str, DatasetInfo] = {
    "cmapss": DatasetInfo(
        key="cmapss",
        name="NASA C-MAPSS Turbofan Engine Degradation Simulation",
        url="https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6",
        license_name="NASA Open Data / Public Domain (US Government Work)",
        expected_size="~12 MB (zip)",
        target_dir=REPO_ROOT / "services" / "pdm" / "data",
        manual_note=(
            "Download CMAPSSData.zip from the NASA Open Data portal (or Kaggle mirror) "
            "and extract train_FD001.txt..test_FD004.txt into services/pdm/data/."
        ),
    ),
    "mvtec": DatasetInfo(
        key="mvtec",
        name="MVTec Anomaly Detection (MVTec AD)",
        url="https://www.mvtec.com/company/research/datasets/mvtec-ad",
        license_name="CC BY-NC-SA 4.0 (Non-Commercial Research)",
        expected_size="~4.9 GB (tar.xz)",
        target_dir=REPO_ROOT / "services" / "vision" / "data",
        manual_note=(
            "Requires accepting the MVTec AD license terms on the website. "
            "Download and extract into services/vision/data/mvtec_ad/."
        ),
    ),
    "dataco": DatasetInfo(
        key="dataco",
        name="DataCo Smart Supply Chain for Big Data Analysis",
        url="https://data.mendeley.com/datasets/8gx2fvg2k6/5",
        license_name="CC BY 4.0",
        expected_size="~95 MB (CSV)",
        target_dir=REPO_ROOT / "services" / "logistics" / "data",
        manual_note=(
            "Download DataCoSupplyChainDataset.csv from Mendeley Data and place it "
            "in services/logistics/data/."
        ),
    ),
    "hai": DatasetInfo(
        key="hai",
        name="HIL-based Augmented ICS (HAI) Security Dataset",
        url="https://github.com/icsdataset/hai",
        license_name="MIT / Research Use (see repository LICENSE)",
        expected_size="~1.2 GB (CSV archives)",
        target_dir=REPO_ROOT / "services" / "security" / "data",
        manual_note=(
            "Clone or download release archives from https://github.com/icsdataset/hai "
            "into services/security/data/."
        ),
    ),
    "neu": DatasetInfo(
        key="neu",
        name="NEU Surface Defect Database (NEU-DET)",
        url="http://faculty.neu.edu.cn/songkechen/zh/zdylm/263270/list/index.htm",
        license_name="Academic / Research Use",
        expected_size="~25 MB (zip)",
        target_dir=REPO_ROOT / "services" / "vision" / "data",
        manual_note=(
            "Download NEU-DET.zip from the official page (or Kaggle mirror) "
            "and extract into services/vision/data/neu_det/."
        ),
    ),
}


def _handle_dataset(info: DatasetInfo, *, dry_run: bool, yes: bool) -> None:
    print(f"=== {info.name} ({info.key}) ===")
    print(f"  Source URL   : {info.url}")
    print(f"  License      : {info.license_name}")
    print(f"  Expected size: {info.expected_size}")
    print(f"  Target dir   : {info.target_dir}")

    if dry_run:
        print("  Action       : [dry-run] No files downloaded.")
        print()
        return

    if not yes:
        print("  Action       : Skipped (pass --yes to confirm download if supported).")
        print(f"  Instructions : {info.manual_note}")
        print()
        return

    info.target_dir.mkdir(parents=True, exist_ok=True)
    if not info.auto_download_url:
        print("  Action       : Automatic download not available for this dataset.")
        print(f"  Instructions : {info.manual_note}")
        print()
        return


def download_cmapss(*, dry_run: bool = False, yes: bool = False) -> None:
    """Print info or download NASA C-MAPSS dataset."""
    _handle_dataset(DATASETS["cmapss"], dry_run=dry_run, yes=yes)


def download_mvtec(*, dry_run: bool = False, yes: bool = False) -> None:
    """Print info or download MVTec AD dataset."""
    _handle_dataset(DATASETS["mvtec"], dry_run=dry_run, yes=yes)


def download_dataco(*, dry_run: bool = False, yes: bool = False) -> None:
    """Print info or download DataCo Smart Supply Chain dataset."""
    _handle_dataset(DATASETS["dataco"], dry_run=dry_run, yes=yes)


def download_hai(*, dry_run: bool = False, yes: bool = False) -> None:
    """Print info or download HAI ICS Security dataset."""
    _handle_dataset(DATASETS["hai"], dry_run=dry_run, yes=yes)


def download_neu(*, dry_run: bool = False, yes: bool = False) -> None:
    """Print info or download NEU-DET surface defect dataset."""
    _handle_dataset(DATASETS["neu"], dry_run=dry_run, yes=yes)


DISPATCH = {
    "cmapss": download_cmapss,
    "mvtec": download_mvtec,
    "dataco": download_dataco,
    "hai": download_hai,
    "neu": download_neu,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="PlantMind dataset download helper.")
    parser.add_argument(
        "--dataset",
        choices=["all", "cmapss", "mvtec", "dataco", "hai", "neu"],
        default="all",
        help="Dataset to inspect or download (default: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print dataset metadata without downloading anything.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm downloads (no downloads happen without this flag).",
    )
    args = parser.parse_args()

    keys = list(DISPATCH.keys()) if args.dataset == "all" else [args.dataset]
    for key in keys:
        DISPATCH[key](dry_run=args.dry_run, yes=args.yes)


if __name__ == "__main__":
    main()
