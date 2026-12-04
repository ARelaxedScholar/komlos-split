import numpy as np
import pandas as pd
import pytest
import komlos_split


def test_low_level_api():
    a = [0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5]
    x = komlos_split.guo_fang_lu(a, 2, 4)
    assert len(x) == 4
    assert all(s in (-1, 1) for s in x)
    assert komlos_split.discrepancy_inf(a, 2, 4, x) >= 0.0


def test_split_ab_pandas_beats_random_smd():
    rng = np.random.default_rng(7)
    n, m = 200, 20
    data = {f"feat_{i}": rng.normal(loc=i * 10.0, scale=1.0 + i, size=n) for i in range(m)}
    data["user_id"] = [f"u_{j}" for j in range(n)]
    df = pd.DataFrame(data)

    ctrl, trt, report = komlos_split.split_ab(df, method="auto", seed=42, return_report=True)
    assert isinstance(ctrl, pd.DataFrame)
    assert isinstance(trt, pd.DataFrame)
    assert len(ctrl) + len(trt) == n
    assert abs(len(ctrl) - len(trt)) <= 4
    assert report.method_used == "gsw"
    assert report.max_smd < report.random_max_smd
    assert report.max_smd < 0.15


def test_split_ab_auto_routes_tall_matrix_to_gfl():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(32, 160))  # n_features = 5 * n_samples -> routes to gfl
    a, b, report = komlos_split.split_ab(x, method="auto", seed=42, return_report=True)
    assert isinstance(a, np.ndarray)
    assert isinstance(b, np.ndarray)
    assert len(a) + len(b) == 32
    assert report.method_used == "gfl"
    assert report.max_smd < report.random_max_smd


def test_rejects_nan_inputs():
    df = pd.DataFrame({"a": [1.0, float("nan"), 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="non-finite"):
        komlos_split.split_ab(df)
