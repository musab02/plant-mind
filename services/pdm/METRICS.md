# PdM Service Metrics

- **Date**: 2026-12-14
- **Dataset**: NASA C-MAPSS FD001 (`train_FD001.txt`: 20631 rows / 100 engines, `test_FD001.txt`: 13096 rows / 100 engines)
- **Split**: Official FD001 train/test split (evaluated on last cycle of each of the 100 test engines)
- **Model**: `HistGradientBoostingRegressor` (`squared_error` + `quantile` 0.10 / 0.90), `RUL_CLIP = 125`, `random_state = 42`
- **Features**: 15 kept sensors (`s2, s3, s4, s6, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`) with 30-cycle rolling mean, std, and slope (60 total features)

## Evaluation Results

| Metric | Value |
|---|---|
| Test RMSE (clipped RUL <= 125) | 13.40 cycles |
| Test MAE (clipped RUL <= 125) | 10.12 cycles |
| Test RMSE (unclipped RUL) | 14.60 cycles |
| 80% PI Coverage (q10..q90) | 70.0% |

## Top Global Sensors (Permutation Importance)

- `s11`: 0.031
- `s9`: 0.030
- `s12`: 0.029
- `s14`: 0.026
- `s3`: 0.021
