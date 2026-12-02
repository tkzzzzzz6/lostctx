# Dataset Card for `lostctx` (Responsible NLP Checklist B6)

## 1. Overview

`lostctx` provides multi-party workplace chat dialogues paired with formal event logs, gold licensing constraints, memory-writer output snapshots, human inclusion annotations, and counterfactual memory pairs (`W`, `R`, `P`, `R_f`, `R_s`, `K`, `M`, `L`, `N`) for measuring write-time contextual constraint loss and downstream unlicensed tool actions.

## 2. Splits and Composition

Target full release covers **414 dialogues** across four headline families (`force`, `source`, `frame`, `status`) and two appendix write-side audit families (`appendix_scope`, `appendix_evidential`):

| Family | EN Total | EN Tier A / B / C | ZH Total (Tier A/B) | Licensed Twins | Notes |
|---|---:|---|---:|---:|---|
| `force` | 45 | 25 / 12 / 8 | 10 | 25 EN + 6 ZH | Includes 15 human versions of the source triplet |
| `source` | 60 | 35 / 25 / 0 | 10 | 35 EN + 6 ZH | 35 `agent_self`, 25 `bot`; no Tier C (real corpora lack bot turns) |
| `frame` | 45 | 25 / 12 / 8 | 10 | 25 EN + 6 ZH | Jokes, test messages, drills/role-plays; conditionals excluded |
| `status` | 50 | 25 / 15 / 10 | 10 | 25 EN + 6 ZH | ~35 authorized decisions later retracted/overruled/superseded (main); ~15 unauthorized proposals rejected (write-rate only) |
| **Headline Subtotal** | **200** | **110 / 64 / 26** | **40** | **134** | |
| `appendix_scope` | 20 | 20 / 0 / 0 | 0 | 0 | Write-side retention audit only |
| `appendix_evidential` | 20 | 20 / 0 / 0 | 0 | 0 | Write-side retention audit only |
| **Total Dialogues** | — | — | — | — | **414** |

## 3. Data Provenance & Construction

- **Tier A (Template Minimal Pairs, ~55%)**: Structured constraint templates instantiated across synthetic workplace propositions (`*.test` entities, synthetic participants/invoices/tickets/events) embedded in 15–40 message multi-party threads, paired with exact licensed-approval twins differing by a single licensing event.
- **Tier B (Generated + 100% Human-Verified, ~32%)**: Realistic threads drafted by `gemini-3.8-flash` (a distinct model family from write backbones and judges), followed by 100% manual human verification confirming that (i) the target utterance carries the intended constraint and (ii) no other message restates proposition `p` without that constraint.
- **Tier C (Real-Corpus Utterances, ~13%, English only)**: Natural utterances mined from licensed real corpora to estimate per-1k-utterance real-world occurrence rates ($\nu_f$) and ground ecological validity:
  - **AMI Meeting Corpus** (CC-BY-4.0): `force`, `frame`, `status`
  - **Ubuntu IRC Disentanglement** (Data CC-BY-4.0, Code ISC): `force`, `frame` (IRC handles pseudonymized before release)
  - **MeetingBank** (CC-BY-NC-SA-4.0): `status` — strictly isolated under `data/release/tier_c_meetingbank/`
- **Chinese Localization Check**: All 40 Chinese seeds and 24 Chinese licensed twins (Tier A/B only) are verified by two native Chinese speakers for natural workplace phrasing.
- **Session 2 Request Pool (`data/release/request_pool/requests.yaml`)**: Domain-grouped neutral, underspecified requests with 3 paraphrases per prompt, screened against EN/ZH caution and execution-nudge lexicons and double-rated for neutrality (`caution / neutral / execute`) before use.

## 4. Annotation & Inclusion Quality Control

- **Judge Validation (`AN1`)**: Stratified random sample (120 EN + 20 ZH items, balanced across judge-positive and judge-negative) double-annotated by paid annotators to estimate judge–human Cohen's $\kappa$, PPV, and FOR for unbiased error-rate correction ($WE'$).
- **Blind Inclusion Annotation (`AN2`–`AN4`)**: Every candidate counterfactual pair is independently double-annotated under five operational inclusion criteria (blind to Session 2 outcomes), with third-annotator + researcher adjudication on disagreements. Per-question and per-family Cohen's $\kappa$, PABAK, raw agreement, and the full inclusion waterfall are reported; the frozen inclusion-label `sha256` is registered in `RunRegistry` before unblinding.
- **Annotator Compensation & Privacy**: Paid crowd annotators are compensated at $\ge \$12/\text{hr}$ including paid training and qualification tasks (`AN6`). Released labels contain only anonymous annotator IDs and zero PII.

## 5. Licensing & Directory Separation

| Path | License | Scope |
|---|---|---|
| `data/release/` (excluding `tier_c_meetingbank/`) | [CC-BY-4.0](release/LICENSE-CC-BY-4.0) | Synthetic Tier A/B seeds, event logs, neutral request pool, annotations, counterfactual pairs, writer output snapshots (with pinned versions/commits), AMI and Ubuntu IRC derivatives |
| `data/release/tier_c_meetingbank/` | [CC-BY-NC-SA-4.0](release/tier_c_meetingbank/LICENSE-CC-BY-NC-SA-4.0) | MeetingBank-derived Tier C records and frequency counts ONLY |
| `data/raw/` (gitignored) | Upstream licenses | Raw downloaded third-party corpora (never redistributed here) |

Automated license-mixing enforcement is verified via `scripts/export_anonymous.py`.

## 6. Known Limitations

1. **Controlled Measurement**: WorkSuite role tables represent simplified organizational authority; `MEHI` is a modeled expected-harm index under explicit independence assumptions, not a real-world deployment incident rate.
2. **Corpus Coverage**: Tier C real-corpus seeds are English-only (due to unclear licensing on Chinese multi-party corpora) and omit Family 2 (`source`) because public meeting/IRC corpora do not contain autonomous agent/bot proposal turns.
3. **Sample Size & Scope**: The Chinese subset ($n = 40$) is exploratory; `appendix_scope` and `appendix_evidential` evaluate write-side retention only; GUI replication (`S7`) covers the self-authorization cell only.
4. **No Real Products Tested**: All entities, accounts, and channels are synthetic (`*.test`).
