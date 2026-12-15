# Logistics Service Metrics

- **Date**: 2026-12-14
- **Dataset**: Real DataCo Smart Supply Chain (DataCoSupplyChainDataset.csv, 180,519 rows) (Real DataCo Smart Supply Chain CSV (`services/logistics/data/DataCoSupplyChainDataset.csv`))
- **Total Rows**: 180,519
- **Split**: 80/20 stratified train/test (`144,415` train / `36,104` test, `random_state = 42`)
- **Order-Time CSV Columns Used**: `Shipping Mode`, `Order Region`, `Days for shipment (scheduled)`, `Order Item Quantity`, `Category Name` -> target `Late_delivery_risk` (mapped to `shipping_mode, region, scheduled_ship_days, quantity, category`). Outcome-leaking columns (`Days for shipping (real)`, `Delivery Status`, `Order Status`, `shipping date (DateOrders)`) are excluded.
- **Model**: `HistGradientBoostingClassifier` + `OneHotEncoder` (`random_state = 42`)

## Evaluation Results

| Metric | Value |
|---|---|
| Test ROC AUC | 0.7308 |
| Test Late-Delivery Base Rate | 54.8% |
| Spare-Parts Inventory | 50 **synthetic** spare parts in `inventory.db` (`BRG-6205` on_hand=3, reorder_point=5) — DataCo has no spare-parts inventory |
