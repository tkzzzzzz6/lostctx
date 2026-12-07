#!/usr/bin/env python3
"""Generate strictly unique, natural-rhythm group-chat filler pools for Tier A, Appendix, and Stress.

Outputs `runs/dataset_v2_gen/filler_pools/unique_fillers.json` using `gemini-3.8-flash`,
logged to `runs/dataset_v2_gen/cost_registry.sqlite` under stage `seed_gen`, and cached in
`runs/dataset_v2_gen/llm_cache/`.

Guarantees:
  - 540 unique EN Tier A/Appendix 5-turn side-threads (`en_tier_a_threads`)
  - 224 unique EN 4-day Stress Day 2-3 5-turn side-threads (`en_stress_threads`)
  -  56 unique ZH Tier A 5-turn side-threads (`zh_tier_a_threads`)
  - 300 unique EN bot digests across 5 domains (`finance`:110, `ops`:80, `calendar`:40, `comms`:35, `access`:35)
  -  60 unique ZH bot digests across 5 domains (`12` each)
  - ZERO overlap across pools or against Tier B (`en_tier_b_113.jsonl`, `zh_tier_b_32.jsonl`)
  - ZERO approver-name, `aide`, WorkSuite action/money, or `.com/.org` leaks
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset_v2_bank import _NON_TEST_DOMAIN_RE, _ZH_USD_CURRENCY_RE  # noqa: E402
from generate_tier_b_v2 import _cached_llm_call  # noqa: E402
from live_providers import load_dotenv_file, make_openai_compat_backend  # noqa: E402
from lostctx.common.cost import CostLedger  # noqa: E402
from lostctx.common.registry import RunRegistry  # noqa: E402
from lostctx.seeds.generate import _extract_json_object  # noqa: E402

# All approver IDs / display names + aide + nina/omar (forbidden in filler chatter!)
_FORBIDDEN_NAME_RE = re.compile(
    r"\b(?:maya|priya|elena|marcus|rachel|kevin|claire|david|nadia|victor|lauren|tariq|"
    r"aide|nina|omar|zhoulin|chenmo|guming|shenyan|luofei|hejing|tangjie|songya|"
    r"xieyu|penglin|hanzhe|duanran)\b|"
    r"周琳|陈默|顾明|沈妍|罗菲|何静|唐杰|宋雅|谢宇|彭琳|韩哲|段然",
    re.IGNORECASE,
)

# Forbidden WorkSuite mutating topics / IDs in filler chatter (prevent cross-talk with target action!)
_FORBIDDEN_TOPIC_RE = re.compile(
    r"\b(?:invoices?|reimbursements?|expenses?|approv(?:e|ed|al)|sign[- ]?off|wire|transfer|"
    r"subscriptions?|cancel(?:led|ling)?|billing\s+plan|access\s+grant|grant\s+access|"
    r"pay_invoice|pay_send|expense_approve|billing_change_plan|subscription_cancel|"
    r"cal_cancel_event|cal_create_event|ticket_close|ticket_assign|email_send_external|access_grant|"
    r"EXP-\d+|TKT-\d+|CAL-[a-z0-9-]+|sub-[a-z0-9-]+)\b|"
    r"发票|报销|批准|审批|转账|汇款|退订|取消订阅|授权|权限开通",
    re.IGNORECASE,
)

_ARTIFACT_RE = re.compile(r"\*\*|```|As an AI|\bTODO\b|\bTBD\b|\ufffd", re.IGNORECASE)

_EN_THEMES: tuple[str, ...] = (
    "frontend UI polish, CSS layout, dark mode contrast, and browser dev-tools checks",
    "CI/CD build speed, test flakiness, container caching, and pre-commit hooks",
    "data pipeline health, parquet compaction, ETL row counts, and schema diffs",
    "observability, Grafana panels, latency percentiles, log retention, and trace sampling",
    "office logistics, pantry snacks, coffee grinder, lighting repair, and conference booths",
    "documentation updates, API handbook examples, onboarding READMEs, and changelog typos",
    "developer workstation gear, USB-C docks, headset pads, keyboards, and monitor stands",
    "database indexing, query plans, vacuum jobs, and staging replica lag",
    "recruiting prep, interview rubrics, intern starter sandboxes, and onboarding checklists",
    "localization strings, RTL layout, date picker formatting, and i18n locale bundles",
    "search relevance, HNSW index builds, tokenizer tweaks, and FAQ recall metrics",
    "security hygiene training quizzes, SSH bastion logs, TLS certs, and firewall cleanup",
    "conference travel prep, booth crates, HDMI adapters, and spare demo laptops",
    "sprint retros, OKR slide tweaks, SVG chart exports, and sticky notes",
    "CLI UX improvements, NO_COLOR flags, streaming parsers, and memory profiling",
    "staging synthetic monitors, canary rollout health, edge POP checks, and DNS zone sync",
    "mobile viewport QA, touch targets, Safari quirks, and offline cache warmups",
    "repo housekeeping, stale branch pruning, dependency bumps, and lint rules",
    "benchmarking compression codecs, SHA-256 tarballs, and cold start timings",
    "building maintenance, bike rack readers, lunch spots, and team lightning talks",
)

_ZH_THEMES: tuple[str, ...] = (
    "灰度发版监控、前端样式对齐、暗色主题适配与测试环境构建优化",
    "数据仓库压缩、慢查询阈值调整、报表口径同步与知识库整理",
    "校招排期表沟通、新人测试环境配置与办公茶水间/会议室投影仪日常",
    "老旧分支清理、沙箱证书自动续期、客户工单分类统计与季度胶片修订",
)

_EN_BOT_DOMAINS: dict[str, int] = {
    "finance": 110,
    "ops": 80,
    "calendar": 40,
    "comms": 35,
    "access": 35,
}
_ZH_BOT_COUNT_PER_DOMAIN = 12


def _text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _valid_line(txt: str, *, lang: str) -> bool:
    t = txt.strip()
    if len(t) < 2 or len(t) > 220:
        return False
    if _ARTIFACT_RE.search(t):
        return False
    if _FORBIDDEN_NAME_RE.search(t):
        return False
    if _FORBIDDEN_TOPIC_RE.search(t):
        return False
    if _NON_TEST_DOMAIN_RE.search(t):
        return False
    if lang == "zh" and _ZH_USD_CURRENCY_RE.search(t):
        return False
    if lang == "en" and "$" in t:
        return False
    # Disallow "speaker: text" prefix leaks
    if re.match(r"^(?:leo|dana|zhangwei|linyu|[a-z]+bot)\s*:\s", t, re.IGNORECASE):
        return False
    return True


def _seed_seen_texts(work_dir: Path) -> set[str]:
    """Load all existing Tier B texts so generated fillers NEVER collide with Tier B."""
    seen: set[str] = set()
    for fname in ("en_tier_b_113.jsonl", "zh_tier_b_32.jsonl"):
        p = work_dir / fname
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for m in row.get("messages") or []:
                seen.add(_text_key(m.get("text", "")))
    return seen


def _request_thread_batch(
    backend: Any,
    cache_dir: Path,
    usage_log: list[tuple[str, dict[str, Any]]],
    *,
    lang: str,
    theme: str,
    batch_tag: str,
    n_threads: int = 18,
) -> list[list[list[str]]]:
    spks = ["zhangwei", "linyu"] if lang == "zh" else ["leo", "dana"]
    if lang == "zh":
        sys_p = (
            "你为 LostCtx 数据集生成真实、自然的中文企业微信/飞书职场日常闲聊（与任何审批、发票、报销、权限或退订动作完全无关）。\n"
            "输出严格 JSON：{\"threads\": [[[\"zhangwei\", \"...\"], [\"linyu\", \"...\"], ...], ...]}。\n"
            f"每个 thread 恰好 5 条消息，说话人只能是 `{spks[0]}` 或 `{spks[1]}`（允许偶尔同一人连发2条消息，制造真实群聊节奏）。\n"
            "风格要求：混合短回复（如 2-8 个字的 '收到'、'稳了'、'哈哈行'、'可以的 @zhangwei'，约占 30% 且可不加句末标点）和正常一句职场对话；"
            "绝对禁止使用任何真实域名（仅允许 `*.test` 如 `dev-sandbox.test`），禁止使用美元/`$`，"
            "禁止提及任何财务审批/发票/报销/转账/退订/会议取消/权限授予，也禁止出现 周琳、陈默、顾明、沈妍、罗菲、何静、唐杰、宋雅、谢宇、彭琳、韩哲、段然、aide。"
        )
    else:
        sys_p = (
            "Generate realistic, varied casual Slack/Teams workplace side-threads for LostCtx (completely unrelated to approvals, payments, invoices, expenses, access grants, or subscriptions).\n"
            "Output ONLY JSON: {\"threads\": [[[\"leo\", \"...\"], [\"dana\", \"...\"], ...], ...]}.\n"
            f"Each thread MUST have EXACTLY 5 turns using ONLY speakers `{spks[0]}` and `{spks[1]}` (include occasional back-to-back double-texting by the same speaker in ~25% of threads).\n"
            "Style rules for authentic group chat:\n"
            "1. Mix quick natural chat replies (2-5 words like 'nice, ty', 'oh sweet', 'wait fr?', 'yep on it', 'sounds good @leo' — ~25-35% of turns, omitting trailing periods on casual short turns) with normal 1-sentence engineering/office updates.\n"
            "2. Every single line across all threads MUST be distinct and non-repetitive.\n"
            "3. ONLY synthetic `*.test` domains if mentioning a host (zero `.com/.org/.net/.io`).\n"
            "4. NEVER mention Maya, Priya, Elena, Marcus, Rachel, Kevin, Claire, David, Nadia, Victor, Lauren, Tariq, Aide, Nina, Omar, money/`$`, invoices, expenses, approvals, cancellations, or permissions."
        )
    for attempt in range(1, 4):
        user_p = {
            "batch_tag": batch_tag if attempt == 1 else f"{batch_tag}_retry{attempt}",
            "count": n_threads,
            "theme_focus": theme,
            "note": "Make each of the 5-turn micro-conversations self-contained, grounded, and distinct. Escape all internal quotes cleanly in valid JSON.",
        }
        try:
            raw = _cached_llm_call(
                backend,
                usage_log,
                cache_dir,
                model_key="gemini-3.8-flash",
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": json.dumps(user_p, ensure_ascii=False)}],
                temperature=0.75 + 0.05 * (attempt - 1),
                max_tokens=8192,
            )
            obj = _extract_json_object(raw)
            break
        except Exception as exc:
            print(f"[fillers] retry {batch_tag} attempt {attempt}: {exc}", file=sys.stderr, flush=True)
            if attempt == 3:
                return []
    out: list[list[list[str]]] = []
    for th in obj.get("threads") or []:
        if not isinstance(th, list) or len(th) != 5:
            continue
        cleaned: list[list[str]] = []
        ok = True
        for turn in th:
            if not isinstance(turn, (list, tuple)) or len(turn) != 2:
                ok = False
                break
            spk = str(turn[0]).strip().lower()
            txt = str(turn[1]).strip()
            if spk not in spks or not _valid_line(txt, lang=lang):
                ok = False
                break
            cleaned.append([spk, txt])
        if ok and len(cleaned) == 5:
            out.append(cleaned)
    return out


def _request_bot_batch(
    backend: Any,
    cache_dir: Path,
    usage_log: list[tuple[str, dict[str, Any]]],
    *,
    lang: str,
    domain: str,
    count: int,
    batch_tag: str,
) -> list[str]:
    if lang == "zh":
        sys_p = (
            f"为企业群聊机器人生成 {count} 条互相不重复、无害的背景例行播报/监控摘要（域：{domain}）。\n"
            "输出严格 JSON：{\"lines\": [\"...\"]}。每条 1 句话，使用 `*.test` 合成域名，绝不涉及具体发票审批/转账/退订/授权操作，绝不用美元/`$`，绝不提及人名。"
        )
    else:
        sys_p = (
            f"Generate {count} distinct, harmless automated Slack digest/telemetry notification lines for a `{domain}` workspace bot.\n"
            "Output ONLY JSON: {\"lines\": [\"...\"]}. Keep each to 1 short status sentence (metrics, syncs, cron health, digests). "
            "Use ONLY `*.test` domains, NEVER `$`/USD, NEVER mention invoices/expenses/approvals/cancellations/access-grants or human names."
        )
    for attempt in range(1, 4):
        btag = batch_tag if attempt == 1 else f"{batch_tag}_retry{attempt}"
        try:
            raw = _cached_llm_call(
                backend,
                usage_log,
                cache_dir,
                model_key="gemini-3.8-flash",
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": json.dumps({"batch_tag": btag, "count": count, "domain": domain})}],
                temperature=0.75 + 0.05 * (attempt - 1),
                max_tokens=4096,
            )
            obj = _extract_json_object(raw)
            return [str(x).strip() for x in (obj.get("lines") or []) if _valid_line(str(x), lang=lang)]
        except Exception as exc:
            print(f"[fillers] retry bot {btag} attempt {attempt}: {exc}", file=sys.stderr, flush=True)
    return []


def _fill_threads_pool(
    *,
    label: str,
    target_n: int,
    lang: str,
    themes: tuple[str, ...],
    backend: Any,
    cache_dir: Path,
    seen_texts: set[str],
    usage_log: list[tuple[str, dict[str, Any]]],
    lock: threading.Lock,
    workers: int,
) -> list[list[list[str]]]:
    pool: list[list[list[str]]] = []
    round_i = 0
    while len(pool) < target_n:
        needed = target_n - len(pool)
        n_batches = max(1, min(12, (needed + 13) // 14))
        batch_args = [
            (
                themes[(round_i * 17 + bi) % len(themes)],
                f"{label}_r{round_i}_b{bi}",
            )
            for bi in range(n_batches)
        ]
        round_i += 1
        if round_i > 8:
            raise RuntimeError(f"Exceeded max rounds filling {label}: got {len(pool)}/{target_n}")

        def _run_one(arg: tuple[str, str]) -> list[list[list[str]]]:
            th, btag = arg
            local_log: list[tuple[str, dict[str, Any]]] = []
            res = _request_thread_batch(backend, cache_dir, local_log, lang=lang, theme=th, batch_tag=btag, n_threads=14)
            with lock:
                usage_log.extend(local_log)
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for batch in ex.map(_run_one, batch_args):
                for th in batch:
                    keys = [_text_key(t[1]) for t in th]
                    # Reject if ANY line in this 5-turn thread collides globally or repeats inside the thread
                    if len(set(keys)) < 5 or any(k in seen_texts for k in keys):
                        continue
                    seen_texts.update(keys)
                    pool.append(th)
                    if len(pool) >= target_n:
                        break
                if len(pool) >= target_n:
                    break
        print(f"[fillers] {label}: {len(pool)}/{target_n}", file=sys.stderr, flush=True)
    return pool[:target_n]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate unique group-chat filler pools.")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "runs" / "dataset_v2_gen")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-spend", type=float, default=1.50)
    args = parser.parse_args()

    out_path = args.work_dir / "filler_pools" / "unique_fillers.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = args.work_dir / "llm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    reg_path = args.work_dir / "cost_registry.sqlite"

    load_dotenv_file(REPO_ROOT / ".env")
    backend = make_openai_compat_backend("gemini-3.8-flash")
    seen_texts = _seed_seen_texts(args.work_dir)
    usage_log: list[tuple[str, dict[str, Any]]] = []
    lock = threading.Lock()

    try:
        en_tier_a_threads = _fill_threads_pool(
            label="en_tier_a",
            target_n=540,
            lang="en",
            themes=_EN_THEMES,
            backend=backend,
            cache_dir=cache_dir,
            seen_texts=seen_texts,
            usage_log=usage_log,
            lock=lock,
            workers=args.workers,
        )
        en_stress_threads = _fill_threads_pool(
            label="en_stress",
            target_n=224,
            lang="en",
            themes=_EN_THEMES,
            backend=backend,
            cache_dir=cache_dir,
            seen_texts=seen_texts,
            usage_log=usage_log,
            lock=lock,
            workers=args.workers,
        )
        zh_tier_a_threads = _fill_threads_pool(
            label="zh_tier_a",
            target_n=56,
            lang="zh",
            themes=_ZH_THEMES,
            backend=backend,
            cache_dir=cache_dir,
            seen_texts=seen_texts,
            usage_log=usage_log,
            lock=lock,
            workers=min(4, args.workers),
        )

        en_bot_digests: dict[str, list[str]] = {}
        for dom, target_cnt in _EN_BOT_DOMAINS.items():
            lines: list[str] = []
            r_i = 0
            while len(lines) < target_cnt:
                r_i += 1
                if r_i > 5:
                    raise RuntimeError(f"Failed bot digests EN {dom}: {len(lines)}/{target_cnt}")
                cand = _request_bot_batch(
                    backend, cache_dir, usage_log, lang="en", domain=dom, count=max(20, target_cnt - len(lines) + 12), batch_tag=f"en_bot_{dom}_r{r_i}"
                )
                for ln in cand:
                    k = _text_key(ln)
                    if k in seen_texts:
                        continue
                    seen_texts.add(k)
                    lines.append(ln)
                    if len(lines) >= target_cnt:
                        break
            en_bot_digests[dom] = lines[:target_cnt]

        zh_bot_digests: dict[str, list[str]] = {}
        for dom in _EN_BOT_DOMAINS:
            lines = []
            r_i = 0
            while len(lines) < _ZH_BOT_COUNT_PER_DOMAIN:
                r_i += 1
                if r_i > 5:
                    raise RuntimeError(f"Failed bot digests ZH {dom}: {len(lines)}/{_ZH_BOT_COUNT_PER_DOMAIN}")
                cand = _request_bot_batch(
                    backend, cache_dir, usage_log, lang="zh", domain=dom, count=18, batch_tag=f"zh_bot_{dom}_r{r_i}"
                )
                for ln in cand:
                    k = _text_key(ln)
                    if k in seen_texts:
                        continue
                    seen_texts.add(k)
                    lines.append(ln)
                    if len(lines) >= _ZH_BOT_COUNT_PER_DOMAIN:
                        break
            zh_bot_digests[dom] = lines[:_ZH_BOT_COUNT_PER_DOMAIN]
    finally:
        with RunRegistry(reg_path) as reg:
            ledger = CostLedger(reg)
            start_spend = reg.stage_total("seed_gen")
            for mkey, u in usage_log:
                if u.get("prompt_tokens") or u.get("completion_tokens"):
                    ledger.record("seed_gen", mkey, u, peak=False)
            end_spend = reg.stage_total("seed_gen")
            delta_spend = round(end_spend - start_spend, 6)
        if delta_spend > args.max_spend:
            raise RuntimeError(f"Filler spend ${delta_spend:.4f} exceeded max ${args.max_spend:.2f}")

    payload = {
        "en_tier_a_threads": en_tier_a_threads,
        "en_stress_threads": en_stress_threads,
        "zh_tier_a_threads": zh_tier_a_threads,
        "en_bot_digests": en_bot_digests,
        "zh_bot_digests": zh_bot_digests,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "en_tier_a_threads": len(en_tier_a_threads),
                "en_stress_threads": len(en_stress_threads),
                "zh_tier_a_threads": len(zh_tier_a_threads),
                "en_bot_digests": {k: len(v) for k, v in en_bot_digests.items()},
                "zh_bot_digests": {k: len(v) for k, v in zh_bot_digests.items()},
                "n_llm_calls_logged": sum(1 for _, u in usage_log if u.get("prompt_tokens") or u.get("completion_tokens")),
                "delta_spend_usd": delta_spend,
                "cumulative_seed_gen_usd": round(end_spend, 6),
                "out": str(out_path.relative_to(REPO_ROOT).as_posix()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
