# Session Failure Autopsy & Byte-Level Brace Audit

Companion to [`README.md`](README.md). Summarizes the initial incident data exported on 2026-12-13 from a local agent session database (`sessions`, `messages`, and `async_delegations`), covering all 5 failed `delegate_task` dispatches, 3 successful schema-free contrasts, verbatim backend error shapes, and the byte-level brace audit that motivated the 12-run logprob ablation.

> **Privacy note:** Raw session exports, transcripts, and payload captures (`raw/`, `transcript-*.txt`, `metrics.json`, `brace_audit.json`, `errors.txt`, `async_delegations.txt`, and `heuristic_scan.json`) are withheld from this public repository. Payload sizes and character offsets below come verbatim from the pre-redaction captures.

---

## Sessions reviewed

| Session | Date | Emitting model | Outcome |
|---|---|---|---|
| `local-2885…56a41c` | 2026-12-11 (contrast) | `qwen4-35b-a3b-w4a16` | 2 schema-free dispatches (`107179`, `107213`), both succeeded |
| `local-488a…e264262` | 2026-12-11 (research batch A) | `qwen4-35b-a3b-w4a16` | 3 attempts, all failed; resumed inline |
| `local-bcd7…3b62` | 2026-12-13 (research batch B) | `qwen4-35b-a3b-w4a16` | 2 attempts failed → schema-free minimal retry succeeded (`107906`) |

---

## The 5 failed attempts

| # | Msg ID | Time (CST) | Category | Parsed `tasks` shape | Raw args | `output_schema`? | Backend error |
|---:|---:|---|---|---|---|---|---|
| 1 | `107317` | Dec 11 12:37:48 | parse fail | string | 8,439 B | yes | `tasks must be a JSON array… (Expecting property name enclosed in double quotes)` |
| 2 | `107322` | Dec 11 12:38:06 | field reject | native array | 5,669 B | yes | `…does not take 'output_schema_note'…` |
| 3 | `107324` | Dec 11 12:38:11 | parse fail | string | 6,180 B | yes | same as #1 |
| 4 | `107886` | Dec 13 12:44:06 | parse fail | string | 6,092 B | yes | same as #1 |
| 5 | `107888` | Dec 13 12:44:11 | parse fail | string | 4,948 B | yes | same as #1 |

---

## Byte-level brace audit (4/4 parse failures)

All four parse-failing payloads are 3-task arrays (each task carrying a nested `output_schema`) with **missing closing braces** and zero string-escaping errors. Inserting only the missing `}` characters makes all four payloads pass `json.loads()` cleanly with no other edits, verified by a string-aware brace scan and AST repair:

| Msg ID | Break offset | Parser state at break | Total `{` / `}` | Missing closes | Schema depth / size |
|---:|---:|---|---|---|---|
| `107317` | 2,947 | inside 1 unclosed object | 63 / 60 | 3 (1/task) | depth 7 / 757 B |
| `107324` | 2,098 | inside 1 unclosed object | 49 / 46 | 3 (1/task) | depth 6 / 499 B |
| `107886` | 1,674 | inside 2 unclosed objects | 60 / 54 | 6 (2/task) | depth 7 / 778 B |
| `107888` | 1,372 | inside 2 unclosed objects | 60 / 54 | 6 (2/task) | depth 7 / 710 B |

Every break lands at the **identical structural position**: the `{` opening Task 1 immediately after Task 0's `output_schema` block. `json.loads()` reports *"Expecting property name enclosed in double quotes"* because the parser is still inside an unclosed object when it expects array context.

### Why key ordering — not depth or size — determined 1 vs. 2 dropped braces per task

`107317` has the exact same schema depth (`7`) as `107886`/`107888` and is larger than `107888`, yet dropped half as many braces. The separating variable is **JSON key ordering creating consecutive closing-brace runs**:

- **`107317` & `107324` (alphabetical key order):** `"items": {...}, "type": "array"` separated closing `items` from closing `findings`. The only multi-brace close at a block boundary was the end of each task (`output_schema` + task object: `"type": "object"}}, {`), where the model emitted `}` instead of `}}` on all 3 tasks (3 missing total).
- **`107886` & `107888` (natural JSON Schema key order):** `"type": "array", "items": {...}` produced **two** consecutive-brace close sites per task:
  - closing `sources` (`107886` needed `}}`, emitted `}`; `107888` omitted `"required"` so it needed `}}}}`, emitted `}}}`), and
  - closing `output_schema` + the task object (needed `}}`, emitted `}`).
  Two off-by-one closes per task × 3 tasks = 6 missing total.

All 18 missing braces across the 4 payloads share one exact mechanism: **dropping one `}` at consecutive-brace close sites**, then cloning Task 0's broken closing sequence onto Tasks 1 and 2 via in-context repetition.

### Why `tasks` arrived as a `string` (not model double-encoding)

Across all 8 recorded `delegate_task` calls, 4/4 valid JSON payloads (including `107322`) arrived as native arrays, 4/4 brace-broken payloads arrived as raw strings, and a sweep of 20,762 assistant messages found **0** valid double-encoded strings on `delegate_task`. That 100% split matches Qwen4's XML tool-call parser (`<parameter=tasks>...</parameter>`, documented in `README-tokenizer.md` line 140 of `Qwen/Qwen4-35B-A3B`), which runs `json.loads()` on the parameter body and falls back to preserving the raw text as a string whenever `JSONDecodeError` is raised. The string type is a downstream symptom of the missing `}`, not a second failure mode.

---

## The natural control (`107322`, failure #2)

Failure #2 (`107322`) failed schema validation because the model invented an unsupported parameter (`output_schema_note`) on all 3 tasks. Crucially, `107322` carried the **exact same 499 B, depth-6 `output_schema` as `107324`**, yet balanced with **0 missing braces** and parsed as a native JSON array — because `"output_schema_note": "..."` sat *after* `"output_schema"`, splitting the task's trailing `}}` into two separate single-`}` closes. That control simultaneously proved the backend accepts `output_schema` when the JSON is well-formed and confirmed that the consecutive-`}` boundary is the trigger.

---

## Successful schema-free contrasts

| Msg ID | Time (CST) | Shape | Size | `output_schema`? | Result |
|---:|---|---|---|---|---|
| `107179` | Dec 11 10:48 | native list, 3 tasks | 7,233 B | no | Dispatched |
| `107213` | Dec 11 10:49 | native list, 1 task | 2,497 B | no | Dispatched |
| `107906` | Dec 13 12:48 | native list, 1 task | 491 B | no | Dispatched |

What these controls ruled out before the ablation began:
- **Backend health:** 6/6 completed delegations in `async_delegations` (Dec 7–13), 0 backend errors.
- **Payload size alone:** `107179` (7,233 B, schema-free) succeeded while smaller schema-bearing calls (`4,948–6,180 B`) failed.
- **Task count alone:** 3-task schema-free succeeded; 0/5 schema-bearing dispatches succeeded (4 consecutive-`}` parse fails + 1 invented-field reject) vs. 3/3 schema-free succeeded.

---

## Cross-tool heuristic scan caveat

A broad regex/JSON sweep of 20,762 assistant tool-calling messages flagged apparent "broken JSON strings" across multiple tools (`skill_view`, `write_file`, `web_extract`, etc.). Those counts are **noise**: any free-text string parameter that merely *starts* with `[` or `{` (e.g. markdown links or code snippets) trips a naive bracket heuristic. Only `delegate_task` carries a strictly array-typed parameter where a string value is definitionally a parser fallback, and there the `0 valid / 4 broken` split isolates malformed JSON cleanly. Whether other tools with deeply nested unconstrained JSON arguments experience the same BPE brace-drop remains an open question.
