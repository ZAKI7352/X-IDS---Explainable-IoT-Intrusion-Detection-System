# =============================================================================
# run_all.py
# Master pipeline runner — executes all 9 scripts in sequence.
# Run this single file to reproduce the entire project end-to-end.
#
# Usage:
#   python run_all.py           # run all stages
#   python run_all.py --from 4  # resume from stage 4
#
# Author : Mohammad Zaki (B01816555)
# Project: Explainable IoT IDS — MSc Cyber Security, UWS
# =============================================================================

import sys
import os
import time
import argparse
import traceback

# ── banner ────────────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   Explainable IoT Intrusion Detection System                 ║
║   SHAP & LIME on the Gotham 2025 Dataset                     ║
║   Author : Mohammad Zaki  (B01816555)                        ║
║   MSc Cyber Security — University of the West of Scotland    ║
╚══════════════════════════════════════════════════════════════╝
"""

STAGES = {
    1: ("Generate Synthetic Dataset",      "scripts.01_generate_dataset",  "generate_dataset"),
    2: ("Data Profiling & EDA",            "scripts.02_data_profiling",    "run_profiling"),
    3: ("Preprocessing Pipeline",          "scripts.03_preprocessing",     "run_preprocessing"),
    4: ("Model Training",                  "scripts.04_model_training",    "run_training"),
    5: ("Model Evaluation",                "scripts.05_evaluation",        "run_evaluation"),
    6: ("SHAP Explainability",             "scripts.06_shap_explainability","run_shap"),
    7: ("LIME Explainability",             "scripts.07_lime_explainability","run_lime"),
    8: ("XAI Quality Metrics",             "scripts.08_xai_quality_metrics","run_xai_metrics"),
    9: ("Trade-off Analysis & Report",     "scripts.09_tradeoff_analysis", "run_tradeoff_analysis"),
}


def run_stage(stage_id: int) -> bool:
    """Import and run a single pipeline stage."""
    name, module_path, func_name = STAGES[stage_id]

    print(f"\n{'='*62}")
    print(f"  STAGE {stage_id}/9 — {name}")
    print(f"{'='*62}")

    try:
        # Dynamic import
        import importlib
        module = importlib.import_module(module_path)
        func   = getattr(module, func_name)
        t0     = time.perf_counter()
        func()
        elapsed = time.perf_counter() - t0
        print(f"\n  ✅  Stage {stage_id} completed in {elapsed:.1f}s")
        return True

    except Exception as e:
        print(f"\n  ❌  Stage {stage_id} FAILED: {e}")
        traceback.print_exc()
        return False


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(description="Run the full X-IDS pipeline")
    parser.add_argument("--from",  type=int, default=1, dest="start",
                        help="Resume from this stage number (1–9)")
    parser.add_argument("--to",    type=int, default=9, dest="end",
                        help="Stop after this stage number (1–9)")
    parser.add_argument("--stage", type=int, default=None,
                        help="Run only this single stage")
    args = parser.parse_args()

    if args.stage:
        start, end = args.stage, args.stage
    else:
        start, end = args.start, args.end

    t_start  = time.perf_counter()
    results  = {}

    for stage_id in range(start, end + 1):
        if stage_id not in STAGES:
            print(f"  [SKIP] Unknown stage {stage_id}")
            continue
        ok = run_stage(stage_id)
        results[stage_id] = "✅ OK" if ok else "❌ FAILED"
        if not ok:
            print(f"\n  Pipeline stopped at stage {stage_id}.")
            break

    total = time.perf_counter() - t_start

    # Final summary
    print(f"\n{'='*62}")
    print(f"  PIPELINE SUMMARY")
    print(f"{'='*62}")
    for sid, status in results.items():
        print(f"  Stage {sid}: {STAGES[sid][0]:<40} {status}")
    print(f"\n  Total time: {total:.1f}s")

    ok_count   = sum(1 for v in results.values() if "OK" in v)
    fail_count = sum(1 for v in results.values() if "FAILED" in v)
    print(f"  Stages passed: {ok_count}/{len(results)}")
    if fail_count == 0:
        print(f"\n  🎉  All stages completed successfully!")
        print(f"  Results saved in: outputs/")
        print(f"  Plots saved in:   outputs/plots/")
        print(f"  Models saved in:  outputs/models/")
        print(f"  Final report:     reports/final_results_summary.csv")
    else:
        print(f"\n  ⚠️   {fail_count} stage(s) failed. Check output above.")


if __name__ == "__main__":
    # Ensure project root is on path
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    main()
