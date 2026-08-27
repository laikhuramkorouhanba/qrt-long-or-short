# Data

The competition dataset is **not included** in this repository. It is the
property of QRT and ENS and is distributed only through the challenge platform.

## How to obtain it

1. Register for an account and enrol in the challenge:
   **Asset Allocation Performance forecasting** (challenge 167),
   https://challengedata.ens.fr/challenges/167
2. Download the data files from the challenge's *Files* section.
3. Place them in this `data/` directory (they are git-ignored, so they will
   never be committed).

## Files the code expects

The notebook reads these filenames from `DATA_DIR` (set at the top of the
notebook, default `./data`):

| File                          | Description                                         |
| ----------------------------- | --------------------------------------------------- |
| `X_train_9xQjqvZ.csv`         | Training features (20-day return and volume windows) |
| `y_train_Ppwhaz8.csv`         | Training target (next-period return)                |
| `X_test_1zTtEnD.csv`          | Test features                                       |
| `sample_submission_SpGVFuH.csv` | Submission template                               |

If your downloaded filenames differ (ENS appends a random suffix per account),
either rename them to match the table above or update the paths in the
notebook's configuration cell.

## Expected columns

- `ROW_ID`, `TS`, `ALLOCATION`, `GROUP`
- `RET_1` ... `RET_20` — daily returns over the 20-day window
- `SIGNED_VOLUME_1` ... `SIGNED_VOLUME_20` — signed trading volume
- `MEDIAN_DAILY_TURNOVER`
- target column in `y_train` (converted to a binary up/down label by the code)
