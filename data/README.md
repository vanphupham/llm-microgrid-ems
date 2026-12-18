# Data format

The measured data used in the study are **not published**. To run the code, put your own file at
`data/historical_data.csv` (or set `EMS_DATA_CSV=/path/to/file.csv`), or create a synthetic file:

```bash
python scripts/make_synthetic_data.py
```

## Required file

One CSV file with a header row and **one row per hour**, in local time without gaps.

| Column | Unit | Description |
|---|---|---|
| `DateTime` | `YYYY-MM-DD HH:MM:SS` | start of the hour |
| `Inflexible Load` | kW | load that cannot be shifted |
| `Flexible Load 1` | kW | flexible load, group 1 |
| `Flexible Load 2` | kW | flexible load, group 2 |
| `PV Power` | kW | PV output (150 kWp plant in the study) |
| `Wind Power` | kW | wind output (132 kW turbine in the study) |

- The total load is the sum of the three load columns. If you have a single load series, put it in
  `Inflexible Load` and set the other two columns to 0.
- Other columns are ignored.
- Values must be numeric and non-negative.

Example:

```csv
DateTime,Inflexible Load,Flexible Load 1,Flexible Load 2,PV Power,Wind Power
2016-01-01 00:00:00,231.2,80.5,104.0,0.0,98.1
2016-01-01 01:00:00,224.9,79.8,101.7,0.0,101.3
```

(The numbers are illustrative, not measured values.)

## Period covered

The notebook uses (Section 1.2, `DataSplit`):

| Use | Period | Weeks |
|---|---|---|
| Search (training score) | 2016 | 8 weeks spread over the year, starting on day 8 and then every 44 days |
| Test (never seen in the search) | 2017 | 12 weeks, each starting at 00:00 on the 8th of a month |

So the file must cover **all of 2016 and 2017**. For other years, change `train_year` and `test_year` in
`DataSplit`.

## Scenario scaling

The study scales the measured profiles: load x 0.5 and wind x 2 (`load_scale`, `wind_scale` in `DataSplit`).
Set both to 1.0 to use your data as it is.

The tariff is not read from the file: the time-of-use prices are set in `Costs` (Section 1.1).
