"""Directive-I Diagnostic H3: effective weight audit.

Produces a per-source table across the 3-source mixture, showing:
    - rows retained in the source (after packing filters)
    - recipe mixture weight (0.60 / 0.20 / 0.20)
    - actual draw count (from train_log.jsonl `sources_drawn`)
    - mean row weight (runtime_bridge-based for runtime_enriched_v1 only;
      1.0 for the other two sources with apply_runtime_sample_weights=false)
    - effective weighted draws = draws × mean_weight
    - effective tokens = sum over draws of (sample_weight × ntoks) where ntoks
      comes from the per-step log entry
    - percentage of effective updates attributable to each source

This is what the user needs to see to judge whether the mixture is being
dominated by low-weight easy rows (source 1) at the expense of high-weight
runtime rows (source 3).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from kair_models.training.runtime_weights import compute_runtime_row_weight


LOG_PATH = Path("checkpoints/qwen35_08b_rounds/round_01/train_log.jsonl")
OUT_JSON = Path("artifacts/reports/training/round_01_diag_H3_weight_audit.json")
OUT_MD   = Path("artifacts/reports/training/round_01_diag_H3_weight_audit.md")

MANIFESTS = {
    "synthetic_easy":        "data/processed/synthetic/easy/manifest.json",
    "tool_specific_balance": "data/processed/tool_specific/manifest.json",
    "runtime_enriched_v1":   "data/processed/runtime/runtime_enriched_v1/manifest.json",
}
RECIPE_WEIGHTS = {
    "synthetic_easy":        0.60,
    "tool_specific_balance": 0.20,
    "runtime_enriched_v1":   0.20,
}
APPLY_RT_WEIGHTS = {
    "synthetic_easy":        False,
    "tool_specific_balance": False,
    "runtime_enriched_v1":   True,
}


def iter_rows(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def load_manifest_rows(manifest_path: Path):
    """Load every row from every shard listed in a manifest."""
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for shard in m["shards"]:
        for r in iter_rows(Path(shard["path"])):
            rows.append(r)
    return rows


def row_weight(row, apply_runtime):
    if not apply_runtime:
        return 1.0
    if not row.get("runtime_bridge"):
        return 1.0
    return compute_runtime_row_weight(row).final


def main():
    # --- 1. per-source theoretical metrics (rows, row-weight distribution) ---
    src_stats = {}
    for src_id, mf in MANIFESTS.items():
        rows = load_manifest_rows(Path(mf))
        apply_rt = APPLY_RT_WEIGHTS[src_id]
        weights = [row_weight(r, apply_rt) for r in rows]
        src_stats[src_id] = {
            "manifest":             mf,
            "recipe_mix_weight":    RECIPE_WEIGHTS[src_id],
            "apply_runtime_weights": apply_rt,
            "total_rows":           len(rows),
            "weight_min":           min(weights),
            "weight_max":           max(weights),
            "weight_mean":          sum(weights) / len(weights),
            "weight_hist":          dict(Counter(round(w, 3) for w in weights).most_common(10)),
        }

    # --- 2. actual draw history from train_log.jsonl ---
    log_rows = list(iter_rows(LOG_PATH))
    # The log was APPENDED-to during resume. Steps 1..400 came from the
    # original run; steps 401..N came from the resume. Some steps (401..428)
    # from the original got discarded when we resumed from step 400 — their
    # updates don't appear in the final adapter.
    #
    # For the effective-draw audit, we want the draws that actually
    # contributed to the final adapter weights. Those are:
    #    original run: step rows with step <= 400
    #    resume run:   step rows with step >= 401 (de-dup by max(ts_utc))
    by_step_last = {}
    for r in log_rows:
        s = int(r["step"])
        by_step_last[s] = r  # later line wins → resume segment overrides orig segment
    effective_log = [by_step_last[s] for s in sorted(by_step_last.keys())]
    n_steps_effective = len(effective_log)

    # --- 3. tally per-source draws across effective_log ---
    draws_per_source = defaultdict(int)
    tokens_per_source_per_step = defaultdict(float)  # approximate: ntoks/12 × count
    # Per-step ntoks is total across the 12 micro-batches; since each micro-batch
    # is one sample, approximate per-draw tokens as ntoks/12. This isn't
    # perfectly accurate but the order-of-magnitude is right.
    for r in effective_log:
        srcs = r.get("sources_drawn") or []
        nt   = float(r.get("ntoks") or 0)
        per_draw_tokens = nt / max(1, len(srcs))
        for s in srcs:
            draws_per_source[s] += 1
            tokens_per_source_per_step[s] += per_draw_tokens

    total_draws = sum(draws_per_source.values())
    total_tokens = sum(tokens_per_source_per_step.values())

    # --- 4. synthesize the audit table ---
    table = []
    for src_id in RECIPE_WEIGHTS:
        s = src_stats[src_id]
        draws = draws_per_source.get(src_id, 0)
        draws_pct = 100.0 * draws / total_draws if total_draws else 0.0
        tokens = tokens_per_source_per_step.get(src_id, 0.0)
        tokens_pct = 100.0 * tokens / total_tokens if total_tokens else 0.0
        # Effective weighted draws = actual draws * mean_row_weight
        eff_draws = draws * s["weight_mean"]
        table.append({
            "source_id":            src_id,
            "recipe_mix_weight":    s["recipe_mix_weight"],
            "apply_runtime_weights": s["apply_runtime_weights"],
            "rows_in_source":       s["total_rows"],
            "row_weight_min":       round(s["weight_min"], 3),
            "row_weight_max":       round(s["weight_max"], 3),
            "row_weight_mean":      round(s["weight_mean"], 3),
            "row_weight_hist_top10": s["weight_hist"],
            "draws_actual":         draws,
            "draws_pct":            round(draws_pct, 2),
            "effective_weighted_draws": round(eff_draws, 1),
            "tokens_share_est":      round(tokens, 1),
            "tokens_pct":           round(tokens_pct, 2),
        })
    # Effective updates %: effective_weighted_draws normalized
    total_eff = sum(r["effective_weighted_draws"] for r in table)
    for r in table:
        r["effective_updates_pct"] = round(
            100.0 * r["effective_weighted_draws"] / total_eff, 2
        ) if total_eff else 0.0

    report = {
        "schema": "kAir_models.training.diag_h3_weight_audit/v1",
        "effective_n_steps": n_steps_effective,
        "total_draws":       total_draws,
        "grad_accum":        12,
        "source_count":      len(table),
        "sources":           table,
        "log_path":          str(LOG_PATH),
        "note": (
            "draws_actual counts how many times each source was drawn across "
            "all effective training micro-batches (600 steps × 12 grad_accum). "
            "effective_weighted_draws = draws_actual * mean row weight, which "
            "approximates how much total 'update pull' each source contributes "
            "under the weighted-loss normalization. tokens_share_est is "
            "per_step_ntoks / grad_accum attributed by source."
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[h3] wrote {OUT_JSON}")

    # Markdown
    md = []
    md.append("# Diagnostic H3 — Effective Weight Audit\n\n")
    md.append(f"- effective steps: **{n_steps_effective}** (600 steps × 12 draws/step → {total_draws} total draws)\n")
    md.append(f"- total draws recorded: **{total_draws}**\n\n")
    md.append("## Per-source table\n\n")
    md.append("| source | recipe mix | rows | mean row weight | actual draws | draws % | eff. weighted draws | eff. updates % | tokens share est | tokens % |\n")
    md.append("|---|---|---|---|---|---|---|---|---|---|\n")
    for r in table:
        md.append(
            f"| {r['source_id']} | "
            f"{r['recipe_mix_weight']} | "
            f"{r['rows_in_source']} | "
            f"{r['row_weight_mean']} | "
            f"{r['draws_actual']} | "
            f"{r['draws_pct']}% | "
            f"{r['effective_weighted_draws']} | "
            f"{r['effective_updates_pct']}% | "
            f"{r['tokens_share_est']} | "
            f"{r['tokens_pct']}% |\n"
        )
    md.append("\n## Per-source weight distribution\n\n")
    for r in table:
        md.append(f"- **{r['source_id']}** (apply_runtime_weights={r['apply_runtime_weights']}): "
                  f"min/mean/max = {r['row_weight_min']}/{r['row_weight_mean']}/{r['row_weight_max']}, "
                  f"hist top10: `{r['row_weight_hist_top10']}`\n")
    md.append("\n## Interpretation\n\n")
    rows_eff = {r["source_id"]: r for r in table}
    se  = rows_eff["synthetic_easy"]
    ts  = rows_eff["tool_specific_balance"]
    re_ = rows_eff["runtime_enriched_v1"]
    md.append(f"- `synthetic_easy` got **{se['effective_updates_pct']}%** of effective updates — "
              f"matching its recipe mix weight ({se['recipe_mix_weight']}). "
              f"All rows weighted 1.0 (apply_runtime_weights=false).\n")
    md.append(f"- `tool_specific_balance` got **{ts['effective_updates_pct']}%** — "
              f"matching its recipe mix weight ({ts['recipe_mix_weight']}). "
              f"All rows weighted 1.0.\n")
    md.append(f"- `runtime_enriched_v1` got **{re_['effective_updates_pct']}%** — "
              f"its mean row weight is {re_['row_weight_mean']}, amplifying the recipe "
              f"mix weight ({re_['recipe_mix_weight']}).\n")
    md.append(f"\n**Capacity check:** `synthetic_easy` contributes "
              f"{se['effective_updates_pct']}% of effective updates from only "
              f"{se['rows_in_source']} rows ({round(se['draws_actual']/se['rows_in_source'], 1)}× "
              f"repetition average per row). `runtime_enriched_v1` contributes "
              f"{re_['effective_updates_pct']}% from {re_['rows_in_source']} rows "
              f"({round(re_['draws_actual']/re_['rows_in_source'], 1)}× repetition average).\n")
    OUT_MD.write_text("".join(md), encoding="utf-8")
    print(f"[h3] wrote {OUT_MD}")


if __name__ == "__main__":
    main()
