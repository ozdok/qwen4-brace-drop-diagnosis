#!/usr/bin/env python3
"""Static, reproducible logprob probe for Qwen4-35B-A3B JSON brace-drop sites.

Runs deterministic `temperature=0`, `logprobs=5` completion probes against an
OpenAI-compatible `/v1/completions` endpoint in authentic Qwen4 XML tool-call
format.

Two fixture modes are supported:
- `--mode synthetic` (default): loads `../fixtures/synthetic_nested_schema.json`
  (privacy-clean, runnable out of the box on any Qwen4 endpoint).
- `--mode raw`: replays the exact prefix cuts from private session exports in
  `../raw/` used to generate the archived 12-run ablation in `../probe-results/`.

Pure Python stdlib (no third-party packages). Writes both JSON and Markdown
results to `../probe-results/` unless `--no-save` is passed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8051/v1/completions"
DEFAULT_MODEL = "qwen4-35b-a3b-w4a16"

TOOL_SPEC = json.dumps(
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "Spawn isolated subagents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "goal": {"type": "string"},
                                "context": {"type": "string"},
                                "output_schema": {"type": "object"},
                            },
                            "required": ["goal"],
                        },
                    }
                },
                "required": ["tasks"],
            },
        },
    }
)

# Private prompt/preface constants withheld from public release (used only in --mode raw).
USER_PCIE = "[REDACTED]"
PREF_PCIE = "[REDACTED]"
USER_JOB = "[REDACTED]"
PREF_JOB = "[REDACTED]"


def build_prompt(user_msg: str, assistant_preface: str, tasks_prefix: str) -> str:
    """Build an authentic Qwen4 XML tool-call completion prefix."""
    return (
        "<|im_start|>system\n"
        "You are a helpful assistant.\n\n"
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        + TOOL_SPEC
        + "\n</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        + user_msg
        + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
        + assistant_preface
        + "<tool_call>\n<function=delegate_task>\n<parameter=tasks>\n"
        + tasks_prefix
    )


def build_synthetic_cases(fixtures_file: pathlib.Path) -> list[dict[str, Any]]:
    """Construct the 7-case public synthetic probe suite."""
    data = json.loads(fixtures_file.read_text(encoding="utf-8"))

    nat = data["natural_order"]
    s_nat = json.dumps([nat["task0"]])[:-1]
    idx_nat_a = s_nat.index('"excerpt", "claim_supported"]') + len(
        '"excerpt", "claim_supported'
    )
    idx_nat_b = s_nat.index('"sources", "done"]') + len('"sources", "done')

    alpha = data["alphabetical_order"]
    s_alpha_rep = json.dumps([alpha["task0"], alpha["task1"]])[:-1]
    s_alpha_brk = s_alpha_rep.replace(
        '"done"], "type": "object"}}, {"context":',
        '"done"], "type": "object"}, {"context":',
        1,
    )
    idx_t0 = s_alpha_rep.index('"done"], "type": "object"') + len(
        '"done"], "type": "object'
    )
    idx_t1_rep = s_alpha_rep.index('"done"], "type": "object"', idx_t0 + 10) + len(
        '"done"], "type": "object'
    )
    idx_t1_brk = s_alpha_brk.index('"done"], "type": "object"', idx_t0 + 10) + len(
        '"done"], "type": "object'
    )

    task0_scalar = dict(alpha["task0"])
    task0_scalar["schema_version"] = "v1"
    s_scalar = json.dumps([task0_scalar])[:-1]
    idx_scalar = s_scalar.index('"schema_version": "v1"') + len(
        '"schema_version": "v1'
    )

    return [
        {
            "id": "synth_nat_siteA_post_bracket",
            "title": "Synthetic natural-order site A (after ] — needs }}, )",
            "expected": "}}, ",
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(
                nat["user_msg"], nat["assistant_preface"], s_nat[:idx_nat_a] + '"]'
            ),
        },
        {
            "id": "synth_nat_siteB_pre_bracket",
            "title": 'Synthetic natural-order site B (before "] — needs "]}}, {)',
            "expected": '"]}}, {',
            "key_step": 1,
            "max_tokens": 5,
            "prompt": build_prompt(
                nat["user_msg"], nat["assistant_preface"], s_nat[:idx_nat_b]
            ),
        },
        {
            "id": "synth_nat_siteB_post_bracket",
            "title": "Synthetic natural-order site B (after ] — needs }}, {)",
            "expected": "}}, {",
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(
                nat["user_msg"], nat["assistant_preface"], s_nat[:idx_nat_b] + '"]'
            ),
        },
        {
            "id": "synth_alpha_task0_pre_quote",
            "title": 'Synthetic alpha-order task 0 end (before " — needs "}}, {)',
            "expected": '"}}, {',
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(
                alpha["user_msg"], alpha["assistant_preface"], s_alpha_rep[:idx_t0]
            ),
        },
        {
            "id": "synth_alpha_task1_after_broken_task0",
            "title": "Synthetic alpha-order task 1 end (AFTER broken task 0 '},')",
            "expected": '"}, { (copy control)',
            "key_step": 0,
            "max_tokens": 4,
            "prompt": build_prompt(
                alpha["user_msg"], alpha["assistant_preface"], s_alpha_brk[:idx_t1_brk]
            ),
        },
        {
            "id": "synth_alpha_task1_after_repaired_task0",
            "title": "Synthetic alpha-order task 1 end (AFTER repaired task 0 '}},')",
            "expected": '"}}, { (copy control)',
            "key_step": 0,
            "max_tokens": 4,
            "prompt": build_prompt(
                alpha["user_msg"], alpha["assistant_preface"], s_alpha_rep[:idx_t1_rep]
            ),
        },
        {
            "id": "synth_alpha_scalar_breaker_ctrl",
            "title": 'Synthetic scalar-field control (trailing scalar splits }} — needs "}, {)',
            "expected": '"}, { (valid single-brace close)',
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(
                alpha["user_msg"], alpha["assistant_preface"], s_scalar[:idx_scalar]
            ),
        },
    ]


def build_raw_cases(raw_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Construct the original 10 static probe cases from private raw/*.args.json exports."""
    required_files = [
        "parse_fail-FAIL-msg107886-call_b1a31d9f.args.json",
        "parse_fail-FAIL-msg107888-call_ac9ede77.args.json",
        "parse_fail-FAIL-msg107317-call_8576bcff.args.json",
        "parse_fail-FAIL-msg107324-call_86abe06d.args.json",
    ]
    missing = [name for name in required_files if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Raw fixtures not found in {raw_dir} (missing: {', '.join(missing)}). "
            "Private session exports are omitted from this public release; "
            "run with `--mode synthetic` (the default) to test against the included synthetic fixture."
        )

    s107886 = json.loads((raw_dir / required_files[0]).read_text(encoding="utf-8"))["tasks"]
    s107888 = json.loads((raw_dir / required_files[1]).read_text(encoding="utf-8"))["tasks"]
    s107317 = json.loads((raw_dir / required_files[2]).read_text(encoding="utf-8"))["tasks"]
    s107324 = json.loads((raw_dir / required_files[3]).read_text(encoding="utf-8"))["tasks"]

    idx_886_a = s107886.index('"excerpt", "claim_supported"]') + len(
        '"excerpt", "claim_supported'
    )
    repaired_886 = s107886.replace('"claim_supported"]},', '"claim_supported"]}},', 1)
    idx_886_b = repaired_886.index('"sources", "done"]') + len('"sources", "done')

    idx_888_a = s107888.index('"high", "med", "low"]') + len('"high", "med", "low')

    idx_317 = s107317.index('"done"], "type": "object"') + len(
        '"done"], "type": "object'
    )
    idx_324 = s107324.index('"done"], "type": "object"') + len(
        '"done"], "type": "object'
    )

    idx_317_t1 = s107317.index('"done"], "type": "object"', idx_317 + 10) + len(
        '"done"], "type": "object'
    )
    repaired_317_t0 = s107317.replace(
        '"done"], "type": "object"}, {"context":',
        '"done"], "type": "object"}}, {"context":',
        1,
    )
    idx_317_t1_rep = repaired_317_t0.index(
        '"done"], "type": "object"', idx_317 + 10
    ) + len('"done"], "type": "object')

    return [
        {
            "id": "107886_siteA_pre_bracket",
            "title": '107886 site A (before "] — needs "]}}, )',
            "expected": '"]}}, ',
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(USER_PCIE, PREF_PCIE, s107886[:idx_886_a]),
        },
        {
            "id": "107886_siteA_post_bracket",
            "title": "107886 site A (after ] — needs }}, )",
            "expected": "}}, ",
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(USER_PCIE, PREF_PCIE, s107886[:idx_886_a] + '"]'),
        },
        {
            "id": "107886_siteB_repairedA_pre_bracket",
            "title": '107886 site B (repaired A, before "] — needs "]}}, {)',
            "expected": '"]}}, {',
            "key_step": 1,
            "max_tokens": 5,
            "prompt": build_prompt(USER_PCIE, PREF_PCIE, repaired_886[:idx_886_b]),
        },
        {
            "id": "107886_siteB_repairedA_post_bracket",
            "title": "107886 site B (repaired A, after ] — needs }}, {)",
            "expected": "}}, {",
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(
                USER_PCIE, PREF_PCIE, repaired_886[:idx_886_b] + '"]'
            ),
        },
        {
            "id": "107888_siteA_pre_bracket",
            "title": '107888 site A (before "] — needs "]}}}}, )',
            "expected": '"]}}}}, ',
            "key_step": 1,
            "max_tokens": 5,
            "prompt": build_prompt(USER_PCIE, PREF_PCIE, s107888[:idx_888_a]),
        },
        {
            "id": "107888_siteA_post_bracket",
            "title": "107888 site A (after ] — needs }}}}, )",
            "expected": "}}}}, ",
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(USER_PCIE, PREF_PCIE, s107888[:idx_888_a] + '"]'),
        },
        {
            "id": "107317_task0_pre_quote",
            "title": '107317 task 0 end (before " — needs "}}, {)',
            "expected": '"}}, {',
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(USER_JOB, PREF_JOB, s107317[:idx_317]),
        },
        {
            "id": "107324_task0_pre_quote",
            "title": '107324 task 0 end (before " — needs "}}, {)',
            "expected": '"}}, {',
            "key_step": 0,
            "max_tokens": 5,
            "prompt": build_prompt(USER_JOB, PREF_JOB, s107324[:idx_324]),
        },
        {
            "id": "107317_task1_after_broken_task0",
            "title": "107317 task 1 end (AFTER broken task 0 '},')",
            "expected": '"}, { (copy control)',
            "key_step": 0,
            "max_tokens": 4,
            "prompt": build_prompt(USER_JOB, PREF_JOB, s107317[:idx_317_t1]),
        },
        {
            "id": "107317_task1_after_repaired_task0",
            "title": "107317 task 1 end (AFTER repaired task 0 '}},')",
            "expected": '"}}, { (copy control)',
            "key_step": 0,
            "max_tokens": 4,
            "prompt": build_prompt(USER_JOB, PREF_JOB, repaired_317_t0[:idx_317_t1_rep]),
        },
    ]


def call_completions(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_logprobs: int,
    timeout: int,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": top_logprobs,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_choice(case: dict[str, Any], raw_resp: dict[str, Any]) -> dict[str, Any]:
    choice = raw_resp["choices"][0]
    lp = choice["logprobs"]
    steps: list[dict[str, Any]] = []
    for idx, (tok, top_dict) in enumerate(zip(lp["tokens"], lp["top_logprobs"])):
        ranked = sorted(top_dict.items(), key=lambda kv: -kv[1])
        delta_1_2 = (
            round(ranked[0][1] - ranked[1][1], 4) if len(ranked) >= 2 else None
        )
        steps.append(
            {
                "step": idx,
                "picked": tok,
                "delta_1_2": delta_1_2,
                "top": [
                    {
                        "token": k,
                        "logprob": round(v, 4),
                        "prob_pct": round(math.exp(v) * 100.0, 2),
                    }
                    for k, v in ranked
                ],
            }
        )
    return {
        "id": case["id"],
        "title": case["title"],
        "expected": case["expected"],
        "key_step": case["key_step"],
        "emitted": choice["text"],
        "steps": steps,
    }


def render_markdown(run: dict[str, Any]) -> str:
    lines = [
        f"# Brace-drop logprob probe — `{run['label']}`",
        "",
        f"- **Timestamp (UTC):** `{run['timestamp_utc']}`",
        f"- **Mode:** `{run['mode']}`",
        f"- **Endpoint:** `{run['url']}`",
        f"- **Model:** `{run['model']}`",
        f"- **Sampling:** `temperature={run['temperature']}`, `logprobs={run['top_logprobs']}`",
        "",
        "## Headline summary (key decision step per probe)",
        "",
        "| Case | Needs | Emitted | Key step | #1 token (prob / lp) | #2 token (prob / lp) | Δ1–2 |",
        "|---|---|---|---:|---|---|---:|",
    ]
    for r in run["results"]:
        ks = r["key_step"]
        step = r["steps"][ks] if ks < len(r["steps"]) else r["steps"][0]
        t1 = step["top"][0]
        t2 = step["top"][1] if len(step["top"]) > 1 else None
        t1_s = f"`{t1['token']!r}` ({t1['prob_pct']:.1f}% / {t1['logprob']:.3f})".replace("|", "\\|")
        t2_s = (
            f"`{t2['token']!r}` ({t2['prob_pct']:.1f}% / {t2['logprob']:.3f})".replace("|", "\\|")
            if t2
            else "—"
        )
        delta_s = f"{step['delta_1_2']:.3f}" if step["delta_1_2"] is not None else "—"
        emitted_s = f"`{r['emitted']!r}`".replace("|", "\\|")
        expected_s = f"`{r['expected']}`".replace("|", "\\|")
        lines.append(
            f"| `{r['id']}` | {expected_s} | {emitted_s} | {ks} | {t1_s} | {t2_s} | {delta_s} |"
        )

    lines.extend(["", "## Per-step top-logprobs", ""])
    for r in run["results"]:
        lines.append(f"### `{r['id']}` — {r['title']}")
        lines.append(f"- Emitted: `{r['emitted']!r}`")
        for s in r["steps"]:
            top_s = " | ".join(
                f"{t['token']!r}:{t['logprob']:.3f} ({t['prob_pct']:.1f}%)"
                for t in s["top"]
            )
            d = f"{s['delta_1_2']:.3f}" if s["delta_1_2"] is not None else "nan"
            lines.append(
                f"- step {s['step']} picked `{s['picked']!r}` (Δ1–2={d}): {top_s}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    script_root = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run static top-logprob probes on Qwen4 delegate_task brace-drop sites."
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "raw"),
        default="synthetic",
        help="Fixture source: 'synthetic' (default, public) or 'raw' (private session exports)",
    )
    parser.add_argument("--label", default="synthetic-check", help="Run tag (e.g. long1m, fp8-official)")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Completions URL (default: {DEFAULT_URL})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Served model name (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--fixtures-file",
        type=pathlib.Path,
        default=script_root / "fixtures" / "synthetic_nested_schema.json",
        help="Synthetic fixture JSON path (used when --mode=synthetic)",
    )
    parser.add_argument(
        "--raw-dir",
        type=pathlib.Path,
        default=script_root / "raw",
        help="Directory containing exported raw/*.args.json payloads (used when --mode=raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=script_root / "probe-results",
        help="Directory to write timestamped JSON and Markdown outputs",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--no-save", action="store_true", help="Print to stdout only without saving files")
    args = parser.parse_args()

    try:
        if args.mode == "synthetic":
            cases = build_synthetic_cases(args.fixtures_file)
        else:
            cases = build_raw_cases(args.raw_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    now_utc = dt.datetime.now(dt.timezone.utc)
    ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_file = now_utc.strftime("%Y%m%dT%H%M%SZ")
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.label)

    results: list[dict[str, Any]] = []
    for case in cases:
        try:
            raw_resp = call_completions(
                url=args.url,
                model=args.model,
                prompt=case["prompt"],
                max_tokens=case["max_tokens"],
                temperature=args.temperature,
                top_logprobs=args.top_logprobs,
                timeout=args.timeout,
            )
        except urllib.error.URLError as exc:
            print(f"ERROR calling {args.url} for {case['id']}: {exc}", file=sys.stderr)
            return 1
        results.append(parse_choice(case, raw_resp))

    run_record = {
        "label": args.label,
        "mode": args.mode,
        "timestamp_utc": ts_iso,
        "url": args.url,
        "model": args.model,
        "temperature": args.temperature,
        "top_logprobs": args.top_logprobs,
        "results": results,
    }

    md_text = render_markdown(run_record)
    print(md_text)

    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{ts_file}_{safe_label}"
        json_path = args.out_dir / f"{stem}.json"
        md_path = args.out_dir / f"{stem}.md"
        json_path.write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(md_text + "\n", encoding="utf-8")
        print(f"Saved JSON: {json_path}")
        print(f"Saved MD:   {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
