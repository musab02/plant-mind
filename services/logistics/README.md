# PlantMind Logistics Service

Provides spare-parts inventory lookups (`inventory.db`), late-delivery risk prediction (`eta_model.joblib`), urgency-weighted supplier selection, and OR-Tools delivery route optimization.

## Dataset & License

- **Dataset**: **DataCo Smart Supply Chain for Big Data Analysis** (`services/logistics/data/DataCoSupplyChainDataset.csv`, `180,519` rows, loaded with `encoding="latin-1"`).
- **Primary Source**: Mendeley Data — `https://data.mendeley.com/datasets/8gx2fvg2k6/5` (DOI: `10.17632/8gx2fvg2k6`), commonly mirrored on Kaggle.
- **License**: **CC BY 4.0** (Creative Commons Attribution 4.0 International on the primary Mendeley Data release; some Kaggle mirrors also list CC0 / Public Domain). Free to share and adapt with attribution.

## Modeling Details

- **Order-Time Features Used**:
  - `Shipping Mode` -> `shipping_mode`
  - `Order Region` -> `region`
  - `Days for shipment (scheduled)` -> `scheduled_ship_days`
  - `Order Item Quantity` -> `quantity`
  - `Category Name` -> `category`
- **Target**: `Late_delivery_risk`
- **Excluded Leakage Columns**: `Days for shipping (real)`, `Delivery Status`, `Order Status`, `shipping date (DateOrders)`, and all post-order fields.
- **Fallbacks & Synthetic Data**:
  - If no CSV is found in `services/logistics/data/`, `train.py` falls back to a seeded 2,500-order synthetic dataset (`random_state=42`).
  - The 50-part spare-parts inventory (`services/logistics/artifacts/inventory.db`, including `BRG-6205`) is **synthetic**, because DataCo contains consumer/retail supply-chain orders rather than plant spare-parts stock.
