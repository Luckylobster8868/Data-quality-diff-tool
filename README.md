# dqdiff

Small tool for diffing two pandas DataFrames for data quality drift - run it
before/after a transform step and see if anything looks broken.

Checks it does:
- schema drift (columns added/removed, dtype changes)
- new nulls (per-column null rate going up)
- distribution shift (mean shift + PSI, works on numeric and categorical)
- cardinality changes (unique count exploding or collapsing)

No config, no expectation suites, just `diff(df1, df2)`.

## why

Great Expectations is great but it's a lot of setup for "did this pipeline
step quietly break something". dqdiff is pandas + numpy only, no config,
gives you a report in milliseconds.

## install

```bash
pip install dqdiff
```

local dev:

```bash
git clone https://github.com/<your-username>/dqdiff.git
cd dqdiff
pip install -e ".[dev]"
```

## usage

```python
from dqdiff import diff

report = diff(df_before, df_after)
report.print()
report.to_dict()      # if you want to log it as json
report.has_alerts     # bool, use this in a pipeline assert
```

sample output:

```
dqdiff report: 3,000 rows -> 3,000 rows

[SCHEMA]
  i new_col: new column
  X id: column dropped

[NULLS]
  X score: null rate 0.0% -> 15.0% (+15.0%)

[DISTRIBUTION]
  X country: PSI=7.288 (big shift)

summary: 3 issue(s), ALERTS
```

### cli

```bash
dqdiff before.csv after.csv
dqdiff before.parquet after.parquet --fail-on alert   # exit 1 in CI if alerts
```

csv / parquet / json all work.

### in a pipeline

```python
from dqdiff import diff

report = diff(raw_df, transformed_df)
report.print()
assert not report.has_alerts, "data quality regression"
```

## thresholds

they're just module constants in `dqdiff/__init__.py`, edit them directly or
monkeypatch before calling `diff()` if you need something different per-call:

- nulls: warn if delta > 1pp, alert if > 3pp
- mean shift: warn if > 0.5 std devs
- PSI: warn > 0.10, alert > 0.25 (the usual credit-risk numbers)
- cardinality: warn if ratio >= 1.5x or <= 0.67x

## perf

each check is one pass per column, nothing copies the whole frame. ran fine
on a few million rows when I tried it. porting to spark should mostly just be
swapping `.isna().mean()` / `.nunique()` / `value_counts()` for the spark
equivalents, haven't actually done it though.

## tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## todo / ideas

- spark support
- `--key` for row-level joins instead of just column aggregates
- html report
- maybe a great-expectations export if anyone actually wants that

## license

MIT
