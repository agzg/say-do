#!/usr/bin/env python3
"""
Extra Credit 2: Mini ablation isolating probabilistic reasoning.

Runs experiments with two prompt variants:
  - prob_on:  Encourages probabilistic decision-making (consider multiple actions, weigh
              uncertainty, occasionally vary when incentives are close)
  - prob_off: Instructs deterministic choice (single best action, consistent rules, no
              deliberate variation)

Compares outcome variables (action share, cooperation rate, fairness, reward, welfare)
between variants to describe the effects of this mechanism.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ABLATION_DIR = Path("outputs/ec2_ablation")
VARIANTS = [
    ("prob_on", "agent=ablation_prob_on", "Probabilistic reasoning ON"),
    ("prob_off", "agent=ablation_prob_off", "Probabilistic reasoning OFF"),
]
# Variants to run experiments for (comment out when done)
# resume_conditions: if set, only run these and merge with existing (e.g. prob_on had partial run)
EXPERIMENT_VARIANTS = [
    ("prob_on", "agent=ablation_prob_on", "Probabilistic reasoning ON", ["life_story_and_bfi"]),  # resume: complete missing
    ("prob_off", "agent=ablation_prob_off", "Probabilistic reasoning OFF", None),
]
OUTCOME_COLS = ["action_mean", "coop_mean", "fairness_mean", "welfare_mean"]


def run_experiments(variant_key: str, overrides: list[str], base_dir: Path, resume_conditions: list[str] | None = None) -> bool:
    """Run run_experiments.py for a variant."""
    output_dir = base_dir / variant_key
    cmd = [
        "uv",
        "run",
        "run_experiments.py",
        f"output.base_dir={output_dir}",
        *overrides,
    ]
    if resume_conditions:
        list_str = "[" + ",".join(str(c) for c in resume_conditions) + "]"
        cmd.append(f"simulation.context_conditions_to_run={list_str}")
    print(f"\n>>> Running experiments for {variant_key}: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent)
    return result.returncode == 0


def run_analysis(variant_key: str, base_dir: Path) -> bool:
    """Run run_analysis.py for a variant's output."""
    output_dir = base_dir / variant_key
    cmd = [
        "uv",
        "run",
        "run_analysis.py",
        f"output.base_dir={output_dir}",
    ]
    print(f"\n>>> Running analysis for {variant_key}: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent)
    return result.returncode == 0


def load_condition_comparison(output_dir: Path) -> pd.DataFrame:
    """Load condition_comparison.csv and add prompt_variant column."""
    path = output_dir / "tables" / "condition_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run analysis first.")
    df = pd.read_csv(path)
    return df


def load_scenario_descriptives(output_dir: Path) -> pd.DataFrame:
    """Load scenario_descriptives.csv and add prompt_variant column."""
    path = output_dir / "tables" / "scenario_descriptives.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run analysis first.")
    df = pd.read_csv(path)
    return df


def build_comparison_report(base_dir: Path, variants: list[tuple[str, str, str]]) -> str:
    """Build a text report comparing outcome variables across variants."""
    parts = []

    parts.append("=" * 70)
    parts.append("EXTRA CREDIT 2: Mini Ablation — Probabilistic Reasoning On/Off")
    parts.append("=" * 70)
    parts.append("")
    parts.append("INTERVENTION:")
    parts.append("  - prob_on:  System prompt encourages probabilistic decision-making:")
    parts.append("    'Use probabilistic decision-making: consider at least two plausible")
    parts.append("    actions, weigh uncertainty and occasionally vary your action when")
    parts.append("    incentives are close. Avoid deterministic fixed rules.'")
    parts.append("  - prob_off: System prompt instructs deterministic choice:")
    parts.append("    'Choose the single best action. Apply consistent rules and do not")
    parts.append("    deliberately vary your action across similar situations.'")
    parts.append("")
    parts.append("HYPOTHESIS: Turning off probabilistic reasoning may reduce behavioral")
    parts.append("variance and strategic exploration, affecting cooperation and fairness.")
    parts.append("")

    condition_rows = []
    desc_rows = []
    for variant_key, _, label in variants:
        output_dir = base_dir / variant_key
        try:
            cc = load_condition_comparison(output_dir)
            cc["prompt_variant"] = variant_key
            condition_rows.append(cc)

            sd = load_scenario_descriptives(output_dir)
            sd["prompt_variant"] = variant_key
            desc_rows.append(sd)
        except FileNotFoundError as e:
            parts.append(f"WARNING: Could not load data for {variant_key}: {e}")
            continue

    if not condition_rows:
        parts.append("No data available. Run experiments and analysis first.")
        return "\n".join(parts)

    cond_df = pd.concat(condition_rows, ignore_index=True)
    desc_df = pd.concat(desc_rows, ignore_index=True)

    parts.append("-" * 70)
    parts.append("OUTCOME COMPARISON BY SCENARIO & CONTEXT CONDITION")
    parts.append("-" * 70)
    parts.append("")

    for scenario in ["public_goods", "negotiation"]:
        parts.append(f"Scenario: {scenario.replace('_', ' ').title()}")
        sub = cond_df[cond_df["scenario"] == scenario]
        for ctx in sorted(sub["context_condition"].unique()):
            parts.append(f"  Context: {ctx}")
            row_sub = sub[sub["context_condition"] == ctx]
            for _, row in row_sub.iterrows():
                v = row["prompt_variant"]
                parts.append(
                    f"    {v}: action={row['action_mean']:.3f} "
                    f"coop={row['coop_mean']:.3f} "
                    f"fairness={row['fairness_mean']:.3f} "
                    f"welfare={row['welfare_mean']:.1f}"
                )
            parts.append("")
        parts.append("")

    parts.append("-" * 70)
    parts.append("SUMMARY TABLE: Mean Outcomes by Prompt Variant (pooled over context)")
    parts.append("-" * 70)
    parts.append("")

    for scenario in ["public_goods", "negotiation"]:
        sub = cond_df[cond_df["scenario"] == scenario]
        agg = sub.groupby("prompt_variant").agg(
            action_mean=("action_mean", "mean"),
            coop_mean=("coop_mean", "mean"),
            fairness_mean=("fairness_mean", "mean"),
            welfare_mean=("welfare_mean", "mean"),
        ).round(4)
        parts.append(f"{scenario}:")
        parts.append(agg.to_string())
        parts.append("")

    parts.append("-" * 70)
    parts.append("EFFECTS ON OUTCOME VARIABLES")
    parts.append("-" * 70)
    parts.append("")

    for scenario in ["public_goods", "negotiation"]:
        sub = cond_df[cond_df["scenario"] == scenario]
        on_vals = sub[sub["prompt_variant"] == "prob_on"]
        off_vals = sub[sub["prompt_variant"] == "prob_off"]
        if on_vals.empty or off_vals.empty:
            continue
        parts.append(f"{scenario}:")
        for col in OUTCOME_COLS:
            if col not in on_vals.columns:
                continue
            diff = float(on_vals[col].mean() - off_vals[col].mean())
            direction = "higher" if diff > 0 else "lower"
            parts.append(f"  {col}: prob_on is {abs(diff):.4f} {direction} than prob_off")
        parts.append("")

    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(
        description="Run EC2 ablation: probabilistic reasoning on vs off"
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="Limit groups (0 = no limit). Use e.g. 3 for faster/budget runs.",
    )
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Skip running experiments; only build report from existing outputs.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip running analysis; assume tables already exist.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=ABLATION_DIR,
        help=f"Base output directory (default: {ABLATION_DIR})",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    overrides = []
    if args.max_groups > 0:
        overrides.append(f"simulation.max_groups={args.max_groups}")

    if not args.skip_experiments:
        for variant_key, agent_override, _, resume_conditions in EXPERIMENT_VARIANTS:
            ok = run_experiments(
                variant_key,
                overrides=[agent_override] + overrides,
                base_dir=base_dir,
                resume_conditions=resume_conditions,
            )
            if not ok:
                print(f"Experiments failed for {variant_key}")
                sys.exit(1)

    if not args.skip_analysis:
        for variant_key, _, _ in VARIANTS:
            ok = run_analysis(variant_key, base_dir=base_dir)
            if not ok:
                print(f"Analysis failed for {variant_key}")
                sys.exit(1)

    report = build_comparison_report(base_dir, VARIANTS)
    report_path = base_dir / "ablation_report.txt"
    report_path.write_text(report)
    print(f"\n>>> Ablation report written to {report_path}\n")
    print(report)


if __name__ == "__main__":
    main()
