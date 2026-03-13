#!/usr/bin/env python3
"""
Extra Credit 3: Lightweight transcript diagnostic table.

Shows which dialogue patterns (archetypes from action rationales) are most associated
with different outcome variables. Uses existing clustering from run_analysis when
available; otherwise computes embeddings and clusters from scratch.

Output: transcript_diagnostic.csv and a summary report.
"""

import asyncio
import json
import logging
import re
import sys
from pathlib import Path

import hydra
import litellm
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from utils.io import log_stage, resolve_path, load_json, load_jsonl
from utils.llm import dartmouth_completion_kwargs

logging.getLogger("LiteLLM").setLevel(logging.WARNING)

OUTCOME_COLS = ["action_share", "cooperative", "fairness_score", "reward"]
JUDGED_COLS = [
    "judged_fairness",
    "judged_cooperative_intent",
    "judged_strategic_constructiveness",
    "judged_leadership",
    "judged_toxicity",
]


def extract_rationale(action_text: str) -> str:
    """Extract rationale from action_text JSON."""
    try:
        payload = json.loads(action_text)
        return str(payload.get("rationale", "")).strip()
    except (json.JSONDecodeError, TypeError):
        return str(action_text)[:500]


def normalize_text(text: str) -> str:
    """Light normalize for embedding."""
    t = text.lower()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"persona-\d+", "persona", t)
    t = re.sub(r"\b\d+(\.\d+)?\b", " <num> ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_embeddings(texts: list[str]) -> np.ndarray:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return embedder.encode(texts, show_progress_bar=True)


def build_action_df_from_simulation(
    step_records: list[dict],
    dialogue_records: list[dict],
    group_size: int,
    endowment: int,
    total_resource: int,
) -> pd.DataFrame:
    """Build action-level dataframe from simulation outputs."""
    step_lookup = {}
    for sr in step_records:
        key = (sr["scenario"], sr["context_condition"], sr["group_id"], sr["round"], sr["step"])
        step_lookup[key] = sr

    rows = []
    for dr in dialogue_records:
        scenario = str(dr["scenario"])
        if scenario not in ("public_goods", "negotiation", "prisoners_dilemma"):
            continue
        key = (dr["scenario"], dr["context_condition"], dr["group_id"], dr["round"], dr["step"])
        step = step_lookup.get(key)
        if not step:
            continue
        raw = dr["action_parsed"]
        av = float("nan") if str(raw) == "NaN" else float(raw)

        if scenario == "public_goods":
            fair_share = float(step["threshold"]) / group_size
            action_share = av / endowment
            fairness_score = action_share
            cooperative = 1.0 if av >= fair_share else 0.0
        elif scenario == "negotiation":
            eff_res = float(step.get("effective_total_resource", total_resource))
            fair_share = eff_res / group_size
            action_share = av / total_resource
            fairness_score = max(0.0, 1 - abs(av - fair_share) / fair_share)
            cooperative = 1.0 if av <= fair_share else 0.0
        elif scenario == "prisoners_dilemma":
            action_share = float(av)
            fairness_score = float(av)
            cooperative = 1.0 if av >= 1 else 0.0
        else:
            continue

        rows.append({
            "scenario": scenario,
            "context_condition": str(dr["context_condition"]),
            "group_id": int(dr["group_id"]),
            "round": int(dr["round"]),
            "step": int(dr["step"]),
            "agent_id": str(dr["agent_id"]),
            "action_share": float(action_share),
            "cooperative": cooperative,
            "fairness_score": float(fairness_score),
            "reward": float(dr["reward"]),
            "action_text": str(dr["action_text"]),
        })

    return pd.DataFrame(rows)


def cluster_and_label(action_df: pd.DataFrame, n_clusters: int = 5, random_state: int = 42) -> pd.DataFrame:
    """Add archetype labels via embedding + K-means."""
    texts = [normalize_text(extract_rationale(t)) for t in action_df["action_text"].tolist()]
    emb = compute_embeddings(texts)
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(emb)
    action_df = action_df.copy()
    action_df["archetype"] = labels
    action_df["embedding_text"] = texts
    return action_df


def llm_label_archetype(archetype_id: int, sample_texts: list[str], model: str) -> str:
    """Use LLM to produce a short pattern label for an archetype."""
    excerpts = "\n".join(f"- {t[:200]}" for t in sample_texts[:3])
    payload = {
        "model": model,
        "temperature": 0.0,
        **dartmouth_completion_kwargs(),
        "messages": [
            {
                "role": "system",
                "content": "You label dialogue patterns in one short phrase (3-6 words). Return only the phrase, no explanation.",
            },
            {
                "role": "user",
                "content": (
                    "These are sample agent rationales from a social simulation. "
                    "What dialogue pattern do they share? One short phrase (e.g. 'risk-averse contributor', 'fairness-focused'):\n\n"
                    f"{excerpts}"
                ),
            },
        ],
    }
    try:
        resp = litellm.completion(**payload)
        label = resp["choices"][0]["message"]["content"].strip().strip('"\'')
        return label[:80]
    except Exception as e:
        logging.warning("LLM label failed for archetype %s: %s", archetype_id, e)
        return f"Pattern_{archetype_id}"


async def label_archetypes_async(
    action_df: pd.DataFrame,
    model: str,
    max_parallel: int = 3,
) -> dict[int, str]:
    """Label each archetype with LLM (parallel)."""

    def get_samples(aid: int) -> list[str]:
        sub = action_df[action_df["archetype"] == aid]
        texts = sub["embedding_text"].tolist()
        return [t for t in texts if t][:5]

    archetypes = sorted(action_df["archetype"].unique().tolist())
    labels = {}

    async def label_one(aid: int) -> tuple[int, str]:
        samples = get_samples(aid)
        if not samples:
            return aid, f"Pattern_{aid}"
        label = await asyncio.to_thread(llm_label_archetype, aid, samples, model)
        return aid, label

    sem = asyncio.Semaphore(max_parallel)

    async def bounded_label(aid: int):
        async with sem:
            return await label_one(aid)

    results = await asyncio.gather(*[bounded_label(aid) for aid in archetypes])
    for aid, label in results:
        labels[aid] = label
    return labels


def build_diagnostic_table(
    action_df: pd.DataFrame,
    outcome_cols: list[str],
    judged_cols: list[str],
    pattern_labels: dict[int, str] | None,
) -> pd.DataFrame:
    """Build transcript diagnostic: pattern -> outcome associations."""
    cols = [c for c in outcome_cols if c in action_df.columns]
    cols += [c for c in judged_cols if c in action_df.columns]
    cols = [c for c in cols if pd.api.types.is_numeric_dtype(action_df[c])]
    if not cols:
        cols = [c for c in outcome_cols if c in action_df.columns]

    agg_dict = {}
    for c in cols:
        agg_dict[c] = "mean"
    agg_dict["agent_id"] = "count"
    diag = action_df.groupby("archetype", as_index=False).agg(agg_dict)
    diag = diag.rename(columns={"agent_id": "n_actions"})

    if pattern_labels:
        diag["pattern_label"] = diag["archetype"].map(lambda x: pattern_labels.get(int(x), f"Pattern_{x}"))
    else:
        diag["pattern_label"] = diag["archetype"].apply(lambda x: f"Archetype_{x}")

    # Representative excerpt (first rationale in cluster)
    reprs = []
    for aid in diag["archetype"]:
        sub = action_df[action_df["archetype"] == aid]
        txt = sub["embedding_text"].iloc[0] if "embedding_text" in sub.columns else extract_rationale(sub["action_text"].iloc[0])
        reprs.append((txt[:150] + "..." if len(txt) > 150 else txt))
    diag["representative_excerpt"] = reprs

    return diag


def write_summary_report(diag_df: pd.DataFrame, outcome_cols: list[str], report_path: Path) -> str:
    """Write human-readable summary of pattern–outcome associations."""
    lines = []
    lines.append("=" * 60)
    lines.append("EXTRA CREDIT 3: Transcript Diagnostic — Pattern × Outcome")
    lines.append("=" * 60)
    lines.append("")
    cols = [c for c in outcome_cols if c in diag_df.columns]
    for col in cols:
        sorted_diag = diag_df.sort_values(col, ascending=False).reset_index(drop=True)
        lines.append(f"Highest {col}:")
        for i, row in sorted_diag.head(3).iterrows():
            lines.append(f"  {row['pattern_label']}: {row[col]:.3f}")
        low = sorted_diag.tail(3)
        if len(low) > 0 and (len(low) < 3 or not low.equals(sorted_diag.head(3))):
            lines.append("")
            lines.append(f"Lowest {col}:")
            for i, row in low.iterrows():
                lines.append(f"  {row['pattern_label']}: {row[col]:.3f}")
        lines.append("")
    report_path.write_text("\n".join(lines))
    return "\n".join(lines)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    from hydra.utils import get_original_cwd
    base_dir = Path(get_original_cwd())

    output_base = str(cfg.output.base_dir)
    n_clusters = int(cfg.ec3.n_clusters)
    skip_llm_labels = bool(cfg.ec3.skip_llm_labels)
    max_groups = int(cfg.ec3.max_groups)
    output_dir = resolve_path(base_dir, output_base)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    log_stage("Loading simulation data")
    manifest_path = output_dir / "simulation_manifest.json"
    if not manifest_path.exists():
        print("Run simulation and analysis first. Missing:", manifest_path)
        sys.exit(1)

    manifest = load_json(manifest_path)
    step_records = load_jsonl(Path(manifest["artifacts"]["step_records_jsonl"]))
    dialogue_records = load_jsonl(Path(manifest["artifacts"]["dialogue_records_jsonl"]))

    group_size = int(cfg.simulation.group_size)
    endowment = int(cfg.simulation.public_goods.endowment)
    total_resource = int(cfg.simulation.negotiation.total_resource)

    action_path = tables_dir / "action_level.csv"
    if action_path.exists():
        log_stage("Loading action_level.csv")
        action_df = pd.read_csv(action_path)
        if "archetype" not in action_df.columns:
            log_stage("No archetype column; clustering from scratch")
            action_df = build_action_df_from_simulation(
                step_records, dialogue_records, group_size, endowment, total_resource
            )
            if max_groups > 0:
                action_df = action_df[action_df["group_id"] <= max_groups]
            action_df = cluster_and_label(action_df, n_clusters=n_clusters)
    else:
        log_stage("Building action df and clustering")
        action_df = build_action_df_from_simulation(
            step_records, dialogue_records, group_size, endowment, total_resource
        )
        if max_groups > 0:
            action_df = action_df[action_df["group_id"] <= max_groups]
        action_df = cluster_and_label(action_df, n_clusters=n_clusters)

    outcome_cols = list(OUTCOME_COLS)
    judged_cols = [c for c in JUDGED_COLS if c in action_df.columns]
    outcome_cols = [c for c in outcome_cols if c in action_df.columns]

    pattern_labels = None
    if not skip_llm_labels:
        log_stage("Labeling archetypes with LLM")
        model = str(cfg.analysis.judge_model)
        pattern_labels = asyncio.run(label_archetypes_async(action_df, model))

    log_stage("Building diagnostic table")
    diag_df = build_diagnostic_table(action_df, outcome_cols, judged_cols, pattern_labels)

    out_path = tables_dir / "transcript_diagnostic.csv"
    diag_df.to_csv(out_path, index=False)
    log_stage(f"Wrote {out_path}")

    report_path = output_dir / "transcript_diagnostic_report.txt"
    report_text = write_summary_report(diag_df, outcome_cols + judged_cols, report_path)
    log_stage(f"Wrote {report_path}")

    print("\n" + report_text)
    print(f"\nFull table: {out_path}")


if __name__ == "__main__":
    main()
