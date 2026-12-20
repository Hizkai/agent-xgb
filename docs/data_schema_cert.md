# Data Schema — CERT Insider Threat r5.2 (Baseline)

## File List

| File | Time Window | Rows | Description |
|---|---|---|---|
| `train_df.parquet` | 2010-01 ~ 2010-08 | 2000 | Training set |
| `test_df.parquet`  | 2010-9 | 1910 | Holdout test set |
| `oot_df.parquet`   | 2010-10 ~        | 1888 | Out-of-time validation set (OOT, basis for North Star metric calculation) |

## Column Definitions

| Column | Type | Description |
|---|---|---|
| `sample_id` | str | Unique user identifier. Example: `"USER001"`. Primary key for evaluation. |
| `urls` | str | URL sequence visited by the user within this time window, separated by `~`. Full URLs including scheme/site/path/params. |
| `timestamps` | str | `~`-separated ISO8601 timestamp sequence, strictly one-to-one aligned by position with `urls`. Example: `"2010-01-02T13:05:00~2010-01-02T13:07:21~..."`. |
| `flag` | int (0/1) | Label. `1` means this user shows one of the malicious insider behaviors within this time window. **The OOT and Test `flag` values are strictly forbidden for feature engineering** and are read only by the evaluator. |

## Background

Derived from CMU CERT Insider Threat Dataset r5.2:
- 2000 enterprise employees × 18 months of web browsing records
- 99 malicious insiders, covering 5 threat scenarios:
  1. After-hours login + USB + uploading data to wikileaks.org
  2. Visiting job-search websites + stealing data with USB before resignation
  3. System administrator installs a keylogger + impersonates a supervisor to send email
  4. Logging into another user's machine to search files + sending them to a personal mailbox
  5. Uploading documents to Dropbox after being laid off

## Quick sanity check

```python
import pandas as pd
for nm in ["train", "test", "oot"]:
    df = pd.read_parquet(f"{nm}_df.parquet")
    print(nm, df.shape, "pos_rate =", df["flag"].mean())
    print("  cols:", df.columns.tolist())
```
