"""Recompute the README / EVALS headline numbers from the committed result files.

Usage: python scripts/headline_numbers.py
No data download or API key is needed: it only reads JSON under agentic/.
"""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def falcon_h1():
    s = _load("agentic/out_falcon/falcon_h1_eval_smooth.json")["summary"]
    agentic = s["agentic"]["mean_r2"]
    others = {k: v["mean_r2"] for k, v in s.items()
              if isinstance(v, dict) and "mean_r2" in v and k not in ("agentic", "recal_fewshot")}
    bug = _load("agentic/out_falcon/falcon_h1_eval_smooth_run1_bug.json")["summary"]["agentic"]["mean_r2"]
    return {
        "frozen": s["frozen"]["mean_r2"],
        "agentic": agentic,
        "paired_gain": s["agentic_minus_frozen"]["mean"],
        "paired_ci95": s["agentic_minus_frozen"]["ci95"],
        "days_improved": s["agentic_minus_frozen"]["days_improved"],
        "days": s["agentic_minus_frozen"]["days"],
        "recal_fewshot": s["recal_fewshot"]["mean_r2"],
        "no_verifier": s["agentic_noverifier"]["mean_r2"],
        # label-free conditions (no labels on the new day) that score above the full agent system
        "baselines_above_agentic": {k: v for k, v in sorted(others.items(), key=lambda kv: -kv[1]) if v > agentic},
        "buggy_run_agentic": bug,
    }


def fourteen_sessions():
    """14-session split-half eval, from the re-run after the embedding-cache fix (out_14sessions_fixed/).

    The pre-fix files in out_14sessions/ are kept for reference only. The Nemotron runs were not
    re-run after the fix; they are the pre-fix runs of the previous pick (v3_split_warmsplit).
    """
    fx = _load("agentic/out_14sessions_fixed/eval_14_fixed.json")
    seeds = [fx] + [_load(f"agentic/out_14sessions_fixed/eval_14_fixed_seed{i}.json") for i in (1, 2)]
    base = fx["baselines"]
    frozen, recal = base["frozen"]["test"], base["recal_fewshot"]["test"]
    # v3 = the variant with the best dev score (dev sessions are the only ones used for decisions)
    candidates = [k for k in fx if k.startswith("v3_")]
    pick = max(candidates, key=lambda k: fx[k]["score"]["dev"])
    v3 = fx[pick]["score"]
    nemo = [_load(f"agentic/out_14sessions/eval_14_final_nemotron_seed{i}.json")["v3_split_warmsplit"]["score"]["test"]
            for i in range(3)]
    return {
        "v3_variant": pick,
        "frozen_test": frozen,
        "recal_test": recal,
        "v3_test": v3["test"],
        "v3_dev": v3["dev"],
        "v3_all": v3["all"],
        "v3_worst": v3["worst"],
        "v3_dev_seeds": [s[pick]["score"]["dev"] for s in seeds],
        "variants": {k: fx[k]["score"] for k in fx if k != "baselines"},
        "gap_closed": (v3["test"] - frozen) / (recal - frozen),
        "v1_test": fx["v1_memory"]["score"]["test"],
        "v1_worst": fx["v1_memory"]["score"]["worst"],
        "prefix_v3_test": _load("agentic/out_14sessions/eval_14_round2.json")["v3_split_warmsplit"]["score"]["test"],
        "nemotron_prefix_test_mean": statistics.mean(nemo),
        "nemotron_prefix_test_runs": nemo,
    }


def pretraining():
    c = _load("demo/out/stage_b_crossval.json")
    le = c["label_efficiency_mean_r2"]
    return {
        "r2_2pct": (le["0.02"]["raw"], le["0.02"]["emb"]),
        "r2_10pct": (le["0.1"]["raw"], le["0.1"]["emb"]),
        "r2_100pct": (le["1.0"]["raw"], le["1.0"]["emb"]),
        "acc_raw": c["selection"]["raw"]["accuracy"],
        "acc_emb": c["selection"]["emb"]["accuracy"],
        "acc_diff_ci95": c["accuracy_diff_emb_minus_raw_95ci"],
    }


def main():
    out = {"falcon_h1": falcon_h1(), "fourteen_sessions": fourteen_sessions(), "pretraining": pretraining()}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
