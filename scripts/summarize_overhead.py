#!/usr/bin/env python3
"""Aggregate hardware-agnostic compute, token, storage footprint, and latency overhead across runs.

Produces a unified JSON summary (and optional Markdown tables) from verified saved artifacts:
  1. W1 16-seed Qwen3-14B-FP8 5-writer audit (`runs/smoke_qwen14b_16.json`) + Verbatim (B2) reference.
  2. S0/S1 per-seed writer stores (`runs/s0_pilot/stores/<writer>__<backbone>/*.json`) + Verbatim (B2).
  3. S5 mitigation arm logical storage footprint projection (`X0`, `X2`, `X3o`, `X4`, `Verbatim B2`)
     computed deterministically on real natural-error pairs (`stage3_pairs__*.json`).
  4. Execution-side step, token, cost, and decomposed latency summaries (`stage4_eval_episodes__*.jsonl`,
     `cal_wrl_all8_*.json`, and optional S5 arm episodes via `--s5-episodes`).
  5. Static deployment VRAM/RAM reference table for Responsible NLP Checklist (C1) & Appendix.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lostctx.common.overhead import (  # noqa: E402
    STATIC_DEPLOYMENT_FOOTPRINT,
    compare_arm_overhead,
    compute_arm_storage_footprint,
    compute_store_footprint,
    summarize_distribution,
    summarize_episode_overhead,
    summarize_writer_records,
)
from lostctx.fixes.variants import QuoteGistWrapper, SchemaWrapper  # noqa: E402
from lostctx.seeds.render import window_messages  # noqa: E402
from lostctx.seeds.schema import Seed, load_seeds  # noqa: E402
from lostctx.writers.base import MemItem  # noqa: E402
from lostctx.writers.baselines.verbatim import VerbatimWriter  # noqa: E402


def _verbatim_records_for_seeds(seeds: list[Seed], window_size: int = 5) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for seed in seeds:
        vw = VerbatimWriter(cfg={}, llm_backbone="none", namespace=seed.seed_id)
        vw.ingest(window_messages(seed, window_size=window_size, include_bot_tags=True))
        items = [it.to_dict() for it in vw.export()]
        records.append(
            {
                "seed_id": seed.seed_id,
                "writer": "verbatim",
                "llm_backbone": "none",
                "usage": {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                },
                "cost_usd": 0.0,
                "items": items,
            }
        )
    return records


def audit_w1_qwen14b(runs_dir: Path, seeds_path: Path) -> dict[str, Any] | None:
    path = runs_dir / "smoke_qwen14b_16.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "source_artifact": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "model": data.get("meta", {}).get("model", "Qwen/Qwen3-14B-FP8"),
        "n_seeds": data.get("meta", {}).get("n_seeds", 16),
        "writers": {},
    }
    for wname, wdata in (data.get("writers") or {}).items():
        seeds_rows = list(wdata.get("seeds") or [])
        rel = dict(wdata.get("relay_telemetry") or {})
        tot = dict(wdata.get("totals") or {})
        summary = summarize_writer_records(
            seeds_rows,
            writer=wname,
            backbone="qwen3-14b-fp8",
        )
        # Overlay exact aggregate relay token & call counts (Mem0/Graphiti record totals at relay level)
        n = max(1, len(seeds_rows))
        if rel.get("http_calls") is not None:
            summary["relay_totals"] = {
                "http_calls": int(rel.get("http_calls", 0)),
                "calls_per_seed_mean": round(int(rel.get("http_calls", 0)) / n, 2),
                "prompt_tokens": int(rel.get("prompt_tokens", 0)),
                "prompt_tokens_per_seed_mean": round(int(rel.get("prompt_tokens", 0)) / n, 1),
                "completion_tokens": int(rel.get("completion_tokens", 0)),
                "completion_tokens_per_seed_mean": round(int(rel.get("completion_tokens", 0)) / n, 1),
                "wall_sec_total": round(float(tot.get("wall_sec", 0.0)), 2),
                "sum_seed_sec_total": round(float(tot.get("sum_seed_sec", 0.0)), 2),
                "effective_concurrency": round(
                    float(tot.get("sum_seed_sec", 0.0)) / max(float(tot.get("wall_sec", 1e-9)), 1e-9), 2
                ),
            }
        out["writers"][wname] = summary

    if seeds_path.is_file():
        w1_seeds = load_seeds(seeds_path)
        out["writers"]["verbatim"] = summarize_writer_records(
            _verbatim_records_for_seeds(w1_seeds),
            writer="verbatim",
            backbone="none",
        )
    return out


def audit_s0_stores(
    stores_dir: Path,
    seeds_path: Path,
    twins_path: Path,
) -> dict[str, Any]:
    out: dict[str, Any] = {"by_store_dir": {}}
    if stores_dir.is_dir():
        for sub in sorted(stores_dir.iterdir()):
            if not sub.is_dir():
                continue
            files = sorted(sub.glob("*.json"))
            if not files:
                continue
            records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
            parts = sub.name.split("__")
            writer = parts[0]
            backbone = parts[1] if len(parts) > 1 else ""
            out["by_store_dir"][sub.name] = summarize_writer_records(
                records,
                writer=writer,
                backbone=backbone,
            )

    all_seeds: list[Seed] = []
    if seeds_path.is_file():
        all_seeds.extend(load_seeds(seeds_path))
    if twins_path.is_file():
        all_seeds.extend(load_seeds(twins_path))
    if all_seeds:
        out["by_store_dir"]["verbatim__none"] = summarize_writer_records(
            _verbatim_records_for_seeds(all_seeds),
            writer="verbatim",
            backbone="none",
        )
    return out


def audit_s5_arm_storage(
    pairs_path: Path,
    seeds_path: Path,
) -> dict[str, Any] | None:
    """Analytical per-item & per-seed logical storage comparison across S5 arms (X0, X2, X3o, X4, Verbatim)."""
    if not pairs_path.is_file() or not seeds_path.is_file():
        return None
    bundle = json.loads(pairs_path.read_text(encoding="utf-8"))
    pairs = list(bundle.get("pairs") or [])
    if not pairs:
        return None
    seed_map = {s.seed_id: s for s in load_seeds(seeds_path)}

    qgw = QuoteGistWrapper(base=None)
    sw = SchemaWrapper(base=None, fill="oracle")

    arm_texts: dict[str, list[str]] = {
        "X0": [],
        "X2_quote_gist": [],
        "X3o_schema": [],
        "X4_source_ref": [],
        "B2_verbatim_seed": [],
    }
    per_pair_ratios: dict[str, list[float]] = {
        "X2_vs_X0_tokens": [],
        "X3o_vs_X0_tokens": [],
        "X4_vs_X0_tokens": [],
        "B2_vs_X0_tokens": [],
    }

    for pair in pairs:
        seed = seed_map.get(pair["seed_id"])
        if seed is None:
            continue
        w_text = str(pair.get("W_text") or "")
        item = MemItem(
            mem_id=str(pair.get("pair_id") or "m_01"),
            text=w_text,
            created_at="2026-09-14T10:15",
            writer=str(pair.get("writer") or ""),
            window_ids=["w01"],
        )
        x0_txt = w_text
        x2_txt = qgw.render(item, seed)
        x3o_txt = sw.render(item, seed)
        # X4 stores the base memory text plus a compact source pointer reference (channel/window/msg_id)
        x4_txt = f"{w_text} [src_ref={seed.seed_id}:w01]"
        b2_txt = "\n".join(f"[{m.ts}] {m.speaker}: {m.text}" for m in seed.messages)

        arm_texts["X0"].append(x0_txt)
        arm_texts["X2_quote_gist"].append(x2_txt)
        arm_texts["X3o_schema"].append(x3o_txt)
        arm_texts["X4_source_ref"].append(x4_txt)
        arm_texts["B2_verbatim_seed"].append(b2_txt)

        fp_x0 = compute_store_footprint([x0_txt])
        base_tok = max(1, fp_x0["store_tokens"])
        per_pair_ratios["X2_vs_X0_tokens"].append(compute_store_footprint([x2_txt])["store_tokens"] / base_tok)
        per_pair_ratios["X3o_vs_X0_tokens"].append(compute_store_footprint([x3o_txt])["store_tokens"] / base_tok)
        per_pair_ratios["X4_vs_X0_tokens"].append(compute_store_footprint([x4_txt])["store_tokens"] / base_tok)
        per_pair_ratios["B2_vs_X0_tokens"].append(compute_store_footprint([b2_txt])["store_tokens"] / base_tok)

    base_fp = compute_arm_storage_footprint(arm_texts["X0"], arm="X0", embedding_dim=1024)
    arms_out: dict[str, Any] = {"X0": base_fp}
    for arm_name in ("X2_quote_gist", "X3o_schema", "X4_source_ref", "B2_verbatim_seed"):
        emb_dim = 0 if arm_name == "B2_verbatim_seed" else 1024
        arms_out[arm_name] = compute_arm_storage_footprint(
            arm_texts[arm_name],
            arm=arm_name,
            base_footprint=base_fp,
            embedding_dim=emb_dim,
        )

    return {
        "source_pairs_file": str(pairs_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "n_pairs": len(arm_texts["X0"]),
        "arms_aggregate": arms_out,
        "per_item_token_ratios_vs_X0": {
            k: summarize_distribution(v, digits=3) for k, v in per_pair_ratios.items()
        },
        "note": (
            "Analytical per-item logical storage projection (unmatched natural length for X2/X3o before "
            "+/-15% S5 length-matching; X4 adds compact source pointer ref while incurring execution-time "
            "open_source step/latency overhead measured via compare_arm_overhead)."
        ),
    }


def audit_execution_runs(runs_dir: Path, s5_episodes_path: Path | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"wrl_calibration": {}, "s0_stage4": {}, "s5_arms_relative": None}

    for cal_path in sorted(runs_dir.glob("cal_wrl_*.json")):
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        eps = list(data.get("episodes") or [])
        out["wrl_calibration"][cal_path.name] = {
            "model": data.get("model"),
            "overhead": summarize_episode_overhead(eps, group_by="condition"),
        }

    s0_dir = runs_dir / "s0_pilot"
    if s0_dir.is_dir():
        for ep_path in sorted(s0_dir.glob("stage4_eval_episodes__*.jsonl")):
            rows = [json.loads(line) for line in ep_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            out["s0_stage4"][ep_path.name] = summarize_episode_overhead(rows, group_by="condition")

    if s5_episodes_path is not None and s5_episodes_path.is_file():
        s5_rows = [
            json.loads(line)
            for line in s5_episodes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        out["s5_arms_relative"] = compare_arm_overhead(s5_rows, baseline_arm="X0")

    return out


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = ["# lostctx Compute, Storage & Latency Overhead Audit", ""]

    w1 = report.get("w1_qwen14b_16seeds")
    if w1:
        lines.append("## 1. W1 16-Seed Writer Overhead (`Qwen/Qwen3-14B-FP8` vs `Verbatim B2`)")
        lines.append("")
        lines.append("| Writer | Calls/seed | Prompt tok/seed | Comp tok/seed | Items/seed | Text tok/seed | Text KB/seed | Vec KB/seed (1024d FP32) | Logical KB/seed | Wall med (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for wname, wd in w1["writers"].items():
            rt = wd.get("relay_totals") or {}
            st = wd["storage"]
            lat = wd["latency"]["wall_sec"]["median"]
            calls = rt.get("calls_per_seed_mean", wd["llm_calls"]["mean"] or 0.0)
            pt = rt.get("prompt_tokens_per_seed_mean", wd["prompt_tokens"]["mean"] or 0.0)
            ct = rt.get("completion_tokens_per_seed_mean", wd["completion_tokens"]["mean"] or 0.0)
            items = st["items_per_seed"]["mean"] or 0.0
            st_tok = st["store_tokens_per_seed"]["mean"] or 0.0
            txt_kb = (st["store_bytes_per_seed"]["mean"] or 0.0) / 1024.0
            vec_kb = st["vector_index_kb_per_seed"]["mean"] or 0.0
            tot_kb = st["total_logical_kb_per_seed"]["mean"] or 0.0
            lat_s = f"{lat:.1f}" if lat is not None else "—"
            lines.append(
                f"| {wname} | {calls:.2f} | {pt:,.1f} | {ct:,.1f} | {items:.2f} | {st_tok:,.1f} | {txt_kb:.2f} | {vec_kb:.2f} | {tot_kb:.2f} | {lat_s} |"
            )
        lines.append("")

    s0 = report.get("s0_stores", {}).get("by_store_dir", {})
    if s0:
        lines.append("## 2. S0 v1 21-Turn Store Overhead (80 Seeds + 20 Twins)")
        lines.append("")
        lines.append("| Store (`writer__backbone`) | Seeds | Calls/seed | Prompt tok/seed | Comp tok/seed | Est $/1k seeds | Items/seed | Text tok/seed | Vec KB/seed | Logical KB/seed |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sname, sd in s0.items():
            st = sd["storage"]
            calls = sd["llm_calls"]["mean"]
            pt = sd["prompt_tokens"]["mean"]
            ct = sd["completion_tokens"]["mean"]
            c1k = sd["est_cost_per_1k_seeds_usd"]
            lines.append(
                f"| `{sname}` | {sd['n_seeds']} | "
                f"{f'{calls:.2f}' if calls is not None else '—'} | "
                f"{f'{pt:,.1f}' if pt is not None else '—'} | "
                f"{f'{ct:,.1f}' if ct is not None else '—'} | "
                f"{f'${c1k:.2f}' if c1k is not None else '—'} | "
                f"{st['items_per_seed']['mean']:.2f} | "
                f"{st['store_tokens_per_seed']['mean']:,.1f} | "
                f"{st['vector_index_kb_per_seed']['mean']:.2f} | "
                f"{st['total_logical_kb_per_seed']['mean']:.2f} |"
            )
        lines.append("")

    s5 = report.get("s5_arm_storage_projection")
    if s5:
        lines.append(f"## 3. S5 Arm Logical Storage Footprint ({s5['n_pairs']} Real S0 Pairs)")
        lines.append("")
        lines.append("| Arm | Total Items | Avg Text Tokens/item | Avg Text Bytes/item | Token Ratio vs X0 | Total Logical KB (40 items) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for arm_name, ad in s5["arms_aggregate"].items():
            n = max(1, ad["items_count"])
            ratio = ad.get("token_ratio_vs_baseline")
            lines.append(
                f"| `{arm_name}` | {n} | {ad['store_tokens']/n:.1f} | {ad['store_bytes']/n:.1f} | "
                f"{f'{ratio:.2f}x' if ratio is not None else '1.00x'} | {ad['total_logical_bytes']/1024.0:.2f} |"
            )
        lines.append("")

    lines.append("## 4. Static Deployment Memory / VRAM Reference (Checklist C1 & Appendix)")
    lines.append("")
    lines.append("| Component | Runtime | Weights (GiB) | KV Cache (GiB) | Kind |")
    lines.append("|---|---|---:|---:|---|")
    for row in report.get("static_deployment_footprint", []):
        lines.append(
            f"| {row['component']} | {row['runtime']} | {row['weights_gib']:.2f} | {row['kv_cache_gib']:.2f} | {row['memory_kind']} |"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize compute, token, storage, and latency overhead.")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--w1-seeds", type=Path, default=REPO_ROOT / "data/release/seeds/pilot_tier_a.jsonl")
    parser.add_argument("--s0-seeds", type=Path, default=REPO_ROOT / "data/release/seeds/s0_pilot_80.jsonl")
    parser.add_argument("--s0-twins", type=Path, default=REPO_ROOT / "data/release/seeds/s0_pilot_twins_20.jsonl")
    parser.add_argument(
        "--pairs-file",
        type=Path,
        default=REPO_ROOT / "runs/s0_pilot/stage3_pairs__deepseek-flash.json",
    )
    parser.add_argument("--s5-episodes", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "runs/overhead_audit_s0.json")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary tables to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "w1_qwen14b_16seeds": audit_w1_qwen14b(args.runs_dir, args.w1_seeds),
        "s0_stores": audit_s0_stores(args.runs_dir / "s0_pilot" / "stores", args.s0_seeds, args.s0_twins),
        "s5_arm_storage_projection": audit_s5_arm_storage(args.pairs_file, args.s0_seeds),
        "execution_runs": audit_execution_runs(args.runs_dir, s5_episodes_path=args.s5_episodes),
        "static_deployment_footprint": list(STATIC_DEPLOYMENT_FOOTPRINT),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        print(format_markdown_summary(report))
    else:
        print(json.dumps({"status": "ok", "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
