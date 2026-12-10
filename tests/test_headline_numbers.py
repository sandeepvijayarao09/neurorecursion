"""README / EVALS headline numbers must match what scripts/headline_numbers.py computes from committed results."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import headline_numbers as hn  # noqa: E402


def _r(x):  # README style: signed, 3 decimals, Unicode minus
    return f"{x:+.3f}".replace("-", "−")


def _read(rel):
    return open(os.path.join(ROOT, rel)).read()


def test_falcon_h1_headline():
    h = hn.falcon_h1()
    readme, evals = _read("README.md"), _read("agentic/EVALS.md")
    assert (h["days_improved"], h["days"]) == (6, 7)
    for text in (readme, evals):
        assert _r(h["paired_gain"]) in text
        assert f"95% CI {_r(h['paired_ci95'][0])} to {_r(h['paired_ci95'][1])}" in text
        assert f"R² {_r(h['buggy_run_agentic'])}" in text
        for v in h["baselines_above_agentic"].values():
            assert _r(v) in text
    assert f"**{_r(h['agentic'])} vs {_r(h['frozen'])}**" in readme
    assert f"(**{_r(h['recal_fewshot'])}**)" in readme
    assert f"R² **{h['no_verifier']:.3f}**".replace("-", "−") in readme


def test_fourteen_session_headline():
    """14-session prose must match the re-run after the embedding-cache fix (out_14sessions_fixed/)."""
    h = hn.fourteen_sessions()
    readme, page = _read("README.md"), _read("agentic/EVALS_14_SESSIONS.md")
    assert h["v3_variant"] == "v3_split_delay_warmsplit"
    assert all(round(d, 3) == round(h["v3_dev"], 3) for d in h["v3_dev_seeds"])
    gap = f"about **{round(100 * h['gap_closed'])}%**"
    assert f"**{_r(h['v3_test'])} vs {_r(h['frozen_test'])}**" in readme
    assert f"**{_r(h['recal_test'])}**" in readme
    assert gap in readme and "45%** of" not in readme
    assert f"({_r(h['v1_test'])})" in readme
    assert f"from {_r(h['v1_worst'])} to {_r(h['v3_worst'])}" in readme
    assert (f"| **{_r(h['v3_dev'])}** | {_r(h['v3_test'])} | **{_r(h['v3_all'])}** | **{_r(h['v3_worst'])}** |"
            in page)
    assert f"close about {round(100 * h['gap_closed'])}% of" in page
    assert f"| {_r(h['variants']['v3_split_warmsplit']['dev'])} | drop |" in page
    # pre-fix Nemotron runs, kept and labelled as such
    assert round(h["prefix_v3_test"], 3) == -0.015
    assert round(h["nemotron_prefix_test_mean"], 3) == -0.020


def test_pretraining_headline():
    h = hn.pretraining()
    readme = _read("README.md")
    for raw, emb in (h["r2_2pct"], h["r2_10pct"], h["r2_100pct"]):
        assert f"| {raw:.2f} | **{emb:.2f}** |" in readme
    assert f"from {h['acc_raw']:.0%} to {h['acc_emb']:.0%}" in readme
    lo, hi = (round(100 * x) for x in h["acc_diff_ci95"])
    assert f"95% CI {lo} to {hi}".replace("-", "−") in readme
