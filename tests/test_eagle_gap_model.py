from eagle_gap_model import T4, T4_MEASURED, from_microbench, predict, scaled, summary


def test_t4_calibration_reproduces_measured_speedups():
    p = predict(T4)
    assert abs(p["eagle3"] / T4_MEASURED["eagle3"] - 1) < 0.005
    assert abs(p["method"] / T4_MEASURED["method"] - 1) < 0.015
    assert abs(p["ratio"] / T4_MEASURED["ratio"] - 1) < 0.015


def test_cheaper_verify_narrows_gap_and_cheaper_drafters_widen_it():
    base = predict(T4)["ratio"]
    assert predict(scaled(T4, verify=0.5))["ratio"] < base
    assert predict(scaled(T4, drafter=0.7))["ratio"] > base


def test_prior_range_is_the_preregistered_one():
    s = summary()["prior_ratio"]
    assert 1.12 < s["q05"] < 1.15 and 1.23 < s["q50"] < 1.26 and 1.37 < s["q95"] < 1.40
    assert s["min"] > 1.05


def test_microbench_identity_recovers_t4():
    ar_m, ar_E = 66.12, 68.27
    c = from_microbench(T4, ms_ar_m=ar_m, ms_q=T4.a * ar_m, ms_verify_m=(1 + T4.d_m) * ar_m,
                        ms_ar_E=ar_E, ms_head_round=T4.b * ar_E, ms_verify_E=(1 + T4.d_E) * ar_E)
    assert abs(predict(c)["ratio"] - predict(T4)["ratio"]) < 1e-9
