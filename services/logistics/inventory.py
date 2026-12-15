"""Seeded SQLite spare-parts inventory store for PlantMind Logistics."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Optional

import numpy as np

from shared.schemas import PartStatus

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DB_PATH = ARTIFACTS_DIR / "inventory.db"
RANDOM_SEED = 42


def _default_suppliers(rng: np.random.Generator, base_lead: float, base_cost: float) -> list[dict[str, Any]]:
    return [
        {
            "name": "SKF Industrial Direct",
            "shipping_mode": "Standard Class",
            "region": "Western Europe",
            "lead_time_days": round(base_lead, 2),
            "unit_cost": round(base_cost, 2),
            "scheduled_ship_days": 4,
            "stops": [
                "Rotterdam Warehouse",
                "Antwerp Consolidation",
                "Frankfurt Hub",
                "Stuttgart Cross-Dock",
                "Plant Gate B",
            ],
        },
        {
            "name": "Motion Air Express",
            "shipping_mode": "First Class",
            "region": "Central Europe",
            "lead_time_days": round(max(1.0, base_lead * 0.42), 2),
            "unit_cost": round(base_cost * 1.45, 2),
            "scheduled_ship_days": 1,
            "stops": [
                "Munich Depot",
                "Frankfurt Air Freight",
                "Nuremberg Hub",
                "Regensburg Cross-Dock",
                "Plant Gate B",
            ],
        },
        {
            "name": "Fastenal Regional",
            "shipping_mode": "Second Class",
            "region": "Western Europe",
            "lead_time_days": round(base_lead * 0.78, 2),
            "unit_cost": round(base_cost * 1.12, 2),
            "scheduled_ship_days": 2,
            "stops": [
                "Dusseldorf Depot",
                "Cologne Hub",
                "Mainz Relay",
                "Mannheim Cross-Dock",
                "Plant Gate B",
            ],
        },
    ]


def seed_inventory_db(db_path: Path = DB_PATH, seed: int = RANDOM_SEED) -> Path:
    """Create and populate a seeded SQLite database with 50 spare parts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    parts: list[tuple[str, int, int, float, float, str, str]] = [
        (
            "BRG-6205",
            3,
            5,
            4.5,
            48.0,
            "Bearings",
            json.dumps(_default_suppliers(rng, base_lead=4.5, base_cost=48.0)),
        )
    ]

    prefixes = ["BRG", "SNS", "VLV", "MTR", "SEL"]
    categories = ["Bearings", "Sensors", "Valves", "Motors", "Seals"]
    for i in range(1, 50):
        idx = i % len(prefixes)
        part_id = f"{prefixes[idx]}-{1000 + i * 17}"
        reorder_pt = int(rng.integers(4, 15))
        on_hand = int(rng.integers(1, 25))
        lead_days = round(float(rng.uniform(2.0, 9.0)), 2)
        unit_cost = round(float(rng.uniform(18.0, 420.0)), 2)
        suppliers = _default_suppliers(rng, base_lead=lead_days, base_cost=unit_cost)
        parts.append(
            (part_id, on_hand, reorder_pt, lead_days, unit_cost, categories[idx], json.dumps(suppliers))
        )

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS inventory")
        conn.execute(
            """
            CREATE TABLE inventory (
                part_id TEXT PRIMARY KEY,
                on_hand INTEGER NOT NULL,
                reorder_point INTEGER NOT NULL,
                lead_time_days REAL NOT NULL,
                unit_cost REAL NOT NULL,
                category TEXT NOT NULL,
                suppliers_json TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO inventory VALUES (?, ?, ?, ?, ?, ?, ?)",
            parts,
        )
        conn.commit()
    return db_path


class InventoryStore:
    """Read-only interface to the SQLite spare-parts inventory."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path

    @classmethod
    def load(cls, db_path: Path = DB_PATH) -> Optional["InventoryStore"]:
        if not db_path.exists():
            return None
        return cls(db_path=db_path)

    def get_part_record(self, part_id: str) -> Optional[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT part_id, on_hand, reorder_point, lead_time_days, unit_cost, category, suppliers_json "
                "FROM inventory WHERE part_id = ?",
                (part_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "part_id": row[0],
            "on_hand": int(row[1]),
            "reorder_point": int(row[2]),
            "lead_time_days": float(row[3]),
            "unit_cost": float(row[4]),
            "category": row[5],
            "suppliers": json.loads(row[6]),
        }

    def get_part_status(self, part_id: str) -> Optional[PartStatus]:
        rec = self.get_part_record(part_id)
        if rec is None:
            return None
        return PartStatus(
            part_id=rec["part_id"],
            on_hand=rec["on_hand"],
            reorder_point=rec["reorder_point"],
            lead_time_days=rec["lead_time_days"],
            needs_reorder=rec["on_hand"] <= rec["reorder_point"],
        )
