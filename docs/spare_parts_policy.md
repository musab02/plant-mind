# Spare Parts & Expedite Policy

## Reorder Rules
- Replenishment is triggered automatically whenever `on_hand <= reorder_point` (`needs_reorder = True`).
- Critical rotating parts such as `BRG-6205` must maintain a minimum safety stock of 5 units.

## Expedite Approval Limits
- **Low / Normal urgency**: Standard or Second Class freight; auto-approved up to \$500.
- **High urgency** (asset health `warning`/`critical` or RUL < 50 cycles): Air freight expedite (`First Class` / `Motion Air Express`) is authorized by **Engineer** or **Admin** roles up to \$2,500 per work order to prevent unplanned Line 2 downtime.
- Operators may view inventory levels but cannot authorize expedited delivery plans or work orders.
