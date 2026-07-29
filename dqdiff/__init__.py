"""dqdiff - quick data quality diff between two dataframes.

basically: point it at a before/after df (or two csv/parquet files) and it'll
tell you if something looks off - new nulls, schema changes, distributions
shifting, cardinality blowing up, etc. no config, no yaml.

usage:
    from dqdiff import diff
    r = diff(df1, df2)
    r.print()

or from the cli:
    python -m dqdiff before.csv after.csv
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

# thresholds - tweak these if they're too noisy for your data
NULL_DELTA_ALERT = 0.01
PSI_WARN = 0.10
PSI_ALERT = 0.25
CARD_RATIO_ALERT = 1.5
MEAN_SHIFT_Z = 0.5


@dataclass
class ColumnIssue:
    column: str
    kind: str  # schema / nulls / distribution / cardinality
    severity: str  # info / warn / alert
    message: str
    before: Any = None
    after: Any = None


@dataclass
class DiffReport:
    n_before: int
    n_after: int
    issues: list = field(default_factory=list)

    def add(self, issue):
        self.issues.append(issue)

    @property
    def has_alerts(self):
        return any(i.severity == "alert" for i in self.issues)

    @property
    def has_warnings(self):
        return any(i.severity in ("warn", "alert") for i in self.issues)

    def to_dict(self) -> dict:
        return {
            "n_before": self.n_before,
            "n_after": self.n_after,
            "issues": [i.__dict__ for i in self.issues],
        }

    def print(self, stream=sys.stdout):
        w = stream.write
        w(f"dqdiff report: {self.n_before:,} rows -> {self.n_after:,} rows\n")
        if not self.issues:
            w("  no issues found\n")
            return
        icon = {"info": "i", "warn": "!", "alert": "X"}
        for kind in ("schema", "nulls", "distribution", "cardinality"):
            group = [i for i in self.issues if i.kind == kind]
            if not group:
                continue
            w(f"\n[{kind.upper()}]\n")
            for i in group:
                w(f"  {icon[i.severity]} {i.column}: {i.message}\n")
        w(f"\nsummary: {len(self.issues)} issue(s), "
          f"{'ALERTS' if self.has_alerts else 'no alerts'}\n")


def _psi(before, after, bins=10):
    # population stability index. numeric cols get quantile-binned off
    # `before`, categorical just compares freq tables directly.
    if before.empty or after.empty:
        return 0.0

    numeric = pd.api.types.is_numeric_dtype(before) and pd.api.types.is_numeric_dtype(after)
    if numeric:
        try:
            edges = np.unique(np.quantile(before.dropna(), np.linspace(0, 1, bins + 1)))
        except (IndexError, ValueError):
            return 0.0
        if len(edges) < 3:
            return 0.0
        b_counts = np.histogram(before.dropna(), bins=edges)[0]
        a_counts = np.histogram(after.dropna(), bins=edges)[0]
    else:
        cats = pd.Index(before.dropna().unique())
        b_counts = before.value_counts().reindex(cats, fill_value=0).values
        a_counts = after.value_counts().reindex(cats, fill_value=0).values
        # stuff that's new in `after` gets lumped into one extra bucket
        extra = after[~after.isin(cats)].dropna()
        if len(extra):
            b_counts = np.append(b_counts, 0)
            a_counts = np.append(a_counts, len(extra))

    # avoid div by zero / log(0) with a tiny floor
    b_pct = np.where(b_counts == 0, 1e-4, b_counts) / max(b_counts.sum(), 1)
    a_pct = np.where(a_counts == 0, 1e-4, a_counts) / max(a_counts.sum(), 1)
    return float(np.sum((a_pct - b_pct) * np.log(a_pct / b_pct)))


def _check_schema(df1, df2, report):
    c1, c2 = set(df1.columns), set(df2.columns)
    for c in sorted(c2 - c1):
        report.add(ColumnIssue(c, "schema", "info", "new column", after=str(df2[c].dtype)))
    for c in sorted(c1 - c2):
        report.add(ColumnIssue(c, "schema", "alert", "column dropped", before=str(df1[c].dtype)))

    common = c1 & c2
    for c in sorted(common):
        t1, t2 = str(df1[c].dtype), str(df2[c].dtype)
        if t1 != t2:
            report.add(ColumnIssue(c, "schema", "warn", f"dtype changed {t1} -> {t2}", t1, t2))
    return common


def _check_nulls(df1, df2, cols, report):
    for c in sorted(cols):
        n1 = float(df1[c].isna().mean())
        n2 = float(df2[c].isna().mean())
        d = n2 - n1
        if d > NULL_DELTA_ALERT:
            sev = "alert" if d > 3 * NULL_DELTA_ALERT else "warn"
            report.add(ColumnIssue(c, "nulls", sev,
                        f"null rate {n1:.1%} -> {n2:.1%} (+{d:.1%})", n1, n2))


def _check_distribution(df1, df2, cols, report):
    for c in sorted(cols):
        s1, s2 = df1[c], df2[c]
        if s1.dropna().empty or s2.dropna().empty:
            continue

        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            m1, sd1 = s1.mean(), s1.std(ddof=0)
            m2 = s2.mean()
            # guard against sd1 being 0/nan (constant column)
            if sd1 and not np.isnan(sd1) and abs(m2 - m1) / sd1 > MEAN_SHIFT_Z:
                report.add(ColumnIssue(c, "distribution", "warn",
                            f"mean shifted {m1:.4g} -> {m2:.4g} ({abs(m2 - m1) / sd1:.2f}sigma)", m1, m2))

        psi = _psi(s1, s2)
        if psi > PSI_ALERT:
            report.add(ColumnIssue(c, "distribution", "alert", f"PSI={psi:.3f} (big shift)", None, psi))
        elif psi > PSI_WARN:
            report.add(ColumnIssue(c, "distribution", "warn", f"PSI={psi:.3f} (moderate shift)", None, psi))


def _check_cardinality(df1, df2, cols, report):
    for c in sorted(cols):
        u1, u2 = int(df1[c].nunique()), int(df2[c].nunique())
        if u1 == 0:
            continue
        ratio = u2 / u1
        if ratio >= CARD_RATIO_ALERT or ratio <= 1 / CARD_RATIO_ALERT:
            direction = "exploded" if ratio > 1 else "collapsed"
            report.add(ColumnIssue(c, "cardinality", "warn",
                        f"unique count {direction}: {u1:,} -> {u2:,} ({ratio:.2f}x)", u1, u2))


def diff(df1: pd.DataFrame, df2: pd.DataFrame) -> DiffReport:
    """compare two dataframes, return a DiffReport"""
    report = DiffReport(n_before=len(df1), n_after=len(df2))
    common = _check_schema(df1, df2, report)
    _check_nulls(df1, df2, common, report)
    _check_distribution(df1, df2, common, report)
    _check_cardinality(df1, df2, common, report)
    return report


# --- cli stuff ---

def _read_any(path):
    # TODO: sniff actual content instead of trusting the extension
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".json"):
        return pd.read_json(path)
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description="diff two dataframes for data-quality drift")
    ap.add_argument("before", help="before file (csv/parquet/json)")
    ap.add_argument("after", help="after file (csv/parquet/json)")
    ap.add_argument("--fail-on", choices=["alert", "warn", "never"], default="alert")
    args = ap.parse_args()

    df1 = _read_any(args.before)
    df2 = _read_any(args.after)
    report = diff(df1, df2)
    report.print()

    if args.fail_on == "never":
        return 0
    if args.fail_on == "warn" and report.has_warnings:
        return 1
    if args.fail_on == "alert" and report.has_alerts:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
