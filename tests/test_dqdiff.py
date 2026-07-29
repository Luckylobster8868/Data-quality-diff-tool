import numpy as np
import pandas as pd
from dqdiff import diff

np.random.seed(0)
N = 5000

def make_df():
    return pd.DataFrame({
        "id": range(N),
        "age": np.random.normal(35, 10, N).round(1),
        "country": np.random.choice(["IN", "US", "UK"], N, p=[0.6, 0.3, 0.1]),
        "score": np.random.uniform(0, 1, N),
    })

def test_no_drift():
    df1 = make_df()
    df2 = df1.copy()
    r = diff(df1, df2)
    assert not r.issues

def test_schema_changes():
    df1 = make_df()
    df2 = df1.drop(columns=["score"]).copy()
    df2["new_col"] = 1
    df2["age"] = df2["age"].astype(str)
    r = diff(df1, df2)
    kinds = {(i.column, i.kind, i.severity) for i in r.issues}
    assert ("score", "schema", "alert") in kinds
    assert ("new_col", "schema", "info") in kinds
    assert ("age", "schema", "warn") in kinds

def test_nulls_show_up():
    df1 = make_df()
    df2 = df1.copy()
    df2.loc[df2.sample(frac=0.2, random_state=1).index, "score"] = np.nan
    r = diff(df1, df2)
    hits = [i for i in r.issues if i.kind == "nulls" and i.column == "score"]
    assert len(hits) == 1
    assert hits[0].severity == "alert"

def test_numeric_mean_shift():
    df1 = make_df()
    df2 = df1.copy()
    df2["age"] = df2["age"] + 25  # nudge it way off
    r = diff(df1, df2)
    hits = [i for i in r.issues if i.kind == "distribution" and i.column == "age"]
    assert hits

def test_categorical_psi_shift():
    df1 = make_df()
    df2 = df1.copy()
    df2["country"] = np.random.choice(["IN", "US", "UK"], N, p=[0.05, 0.05, 0.9])
    r = diff(df1, df2)
    hits = [i for i in r.issues if i.kind == "distribution" and i.column == "country"]
    assert hits

def test_cardinality_blowup():
    df1 = make_df()
    df2 = df1.copy()
    df2["country"] = [f"country_{i}" for i in range(N)]  # 3 uniques -> N uniques
    r = diff(df1, df2)
    hits = [i for i in r.issues if i.kind == "cardinality" and i.column == "country"]
    assert hits

def test_empty_df_no_crash():
    df1 = pd.DataFrame({"a": pd.Series(dtype=float)})
    df2 = pd.DataFrame({"a": pd.Series(dtype=float)})
    r = diff(df1, df2)
    assert r.n_before == 0 and r.n_after == 0

def test_all_nulls_no_crash():
    # edge case that used to blow up the psi calc, just check it doesn't throw
    df1 = pd.DataFrame({"a": [None, None, None]})
    df2 = pd.DataFrame({"a": [None, None, 1]})
    diff(df1, df2)

def test_to_dict_is_json_safe():
    df1 = make_df()
    df2 = df1.copy()
    df2["age"] = df2["age"] + 25
    r = diff(df1, df2)
    d = r.to_dict()
    assert isinstance(d, dict) and "issues" in d
    assert d["n_before"] == N


if __name__ == "__main__":
    import sys, traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests)-failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
