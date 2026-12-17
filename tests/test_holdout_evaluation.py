"""Checks for the frozen holdout evaluation (run on development data only)."""
import numpy as np, pandas as pd, pytest
from src.models import holdout_evaluation as he
from src.models import spike_experiment as sx


@pytest.fixture(scope="module")
def spike_data():
    return sx.make_dataset(with_weather=False)


def test_no_training_target_in_holdout(spike_data):
    A, _ = spike_data
    tr, ho = he.split(A, he.DRY_TRAIN_TARGET_END, he.DRY_HOLDOUT_START)
    assert tr.target_date.max() <= pd.Timestamp(he.DRY_TRAIN_TARGET_END) < ho.index.min()


def test_models_are_frozen_holdout_labels_do_not_matter(spike_data):
    """Flipping every holdout label must not change any holdout prediction."""
    A, feats = spike_data
    tr, ho = he.split(A, he.DRY_TRAIN_TARGET_END, he.DRY_HOLDOUT_START)
    p1 = sx.fit_predict("C2", feats, tr, ho)
    B = A.copy(); m = B.index >= he.DRY_HOLDOUT_START; B.loc[m, "spike"] = 1 - B.loc[m, "spike"]
    tr2, ho2 = he.split(B, he.DRY_TRAIN_TARGET_END, he.DRY_HOLDOUT_START)
    np.testing.assert_allclose(p1, sx.fit_predict("C2", feats, tr2, ho2))


def test_holdout_rows_only_after_original_data_end(tmp_path):
    f = tmp_path / "h.csv"
    pd.DataFrame({"Date": ["2026-03-09", "2026-03-20"], "Item": "Carrot", "Type": "Wholesale",
                  "Market": "Dambulla", "Price": [100.0, 0.0]}).to_csv(f, index=False)
    raw = he.load_prices(str(f)); base = he.load_raw()
    assert len(raw) == len(base) + 1                       # the 9 March row is ignored (already in the dataset)
    assert raw.Price.iloc[-1] != raw.Price.iloc[-1]        # zero price became missing (NaN)


def test_bootstrap_keeps_whole_weeks_together(spike_data):
    A, _ = spike_data
    _, ho = he.split(A, he.DRY_TRAIN_TARGET_END, he.DRY_HOLDOUT_START)
    weeks = np.sort(ho.index.unique().to_numpy()); by_week = {w: g for w, g in ho.groupby(level=0)}
    s = pd.concat([by_week[w] for w in sx.block_bootstrap_weeks(weeks, np.random.default_rng(0))])
    for w, g in s.groupby(level=0):
        assert len(g) % len(by_week[w]) == 0              # each sampled week appears with all its vegetables


def test_inconclusive_when_fewer_than_20_weeks(spike_data):
    A, _ = spike_data
    raw = he.load_raw()
    short = raw[raw.Date <= "2025-07-20"]                  # leaves well under 20 holdout weeks
    res, _ = he.spike_part(short, he.DRY_TRAIN_TARGET_END, he.DRY_HOLDOUT_START, np.random.default_rng(0))
    assert res["weeks"] < he.MIN_WEEKS and res["H1_verdict"] == res["H2_verdict"] == "inconclusive"


def test_real_run_requires_holdout_file():
    import subprocess, sys
    r = subprocess.run([sys.executable, "-m", "src.models.holdout_evaluation"], capture_output=True, text=True)
    assert r.returncode != 0 and "dry-run" in r.stderr
