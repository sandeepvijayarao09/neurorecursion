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
    h = hn.fourteen_sessions()
    readme = _read("README.md")
    assert f"**{_r(h['v3_test'])} vs {_r(h['frozen_test'])}**" in readme
    assert f"**{_r(h['recal_test'])}**" in readme
    assert f"about **{round(100 * h['gap_closed'])}%**" in readme
    assert f"({_r(h['v1_test'])})" in readme
    assert round(h["nemotron_test_mean"], 3) == -0.020


def test_pretraining_headline():
    h = hn.pretraining()
    readme = _read("README.md")
    for raw, emb in (h["r2_2pct"], h["r2_10pct"], h["r2_100pct"]):
        assert f"| {raw:.2f} | **{emb:.2f}** |" in readme
    assert f"from {h['acc_raw']:.0%} to {h['acc_emb']:.0%}" in readme
    lo, hi = (round(100 * x) for x in h["acc_diff_ci95"])
    assert f"95% CI {lo} to {hi}".replace("-", "−") in readme
