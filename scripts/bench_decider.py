"""Benchmark the overlap decider on labelled cases: accuracy, false negatives, latency, and a
threshold sweep. The key failure metric is false negatives: a real interruption (needs_response
or correction) that we'd have talked over.

    uv run python scripts/bench_decider.py                 # DeepSeek (default)
    DECIDER=ollama uv run python scripts/bench_decider.py  # local decision model, when available
    uv run python scripts/bench_decider.py --cases logs/real_calls.jsonl --runs 3
    uv run python scripts/bench_decider.py --no-fast-path  # decider alone
    uv run python scripts/bench_decider.py --prefix        # growing partials, like the live loop
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server.backchannel import FastPath, classify  # noqa: E402
from server.config import settings  # noqa: E402
from server.decider.base import make_decider  # noqa: E402
from server.policy import LABELS, YIELD_LABELS, yield_probability  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else float("nan")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(ROOT / "scripts" / "eval_cases.jsonl"))
    ap.add_argument("--runs", type=int, default=1, help="repeat each case (latency stats)")
    ap.add_argument("--no-fast-path", action="store_true")
    ap.add_argument("--concurrency", type=int, default=1, help="1 = realistic latency")
    ap.add_argument("--prefix", action="store_true",
                    help="mirror the live loop: classify each growing word-prefix; p_yield = max over prefixes "
                         "(the session yields on the first prefix over threshold)")
    args = ap.parse_args()

    if settings.decider == "deepseek" and not settings.deepseek_api_key:
        sys.exit("DEEPSEEK_API_KEY is not set (copy .env.example to .env)")
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    decider = make_decider(settings)
    await decider.warmup()
    sem = asyncio.Semaphore(args.concurrency)
    results = []

    async def run(case):
        if args.prefix:
            words = case["user"].split()
            parts = [await run_one({**case, "user": " ".join(words[:k])}) for k in range(1, len(words) + 1)]
            ok = [r for r in parts if r["p_yield"] is not None]
            worst = max(ok, key=lambda r: r["p_yield"]) if ok else parts[-1]
            return {**case, **{k: v for k, v in parts[-1].items() if k not in ("user", "label", "agent")},
                    "p_yield": worst["p_yield"], "yield_prefix": worst["user"], "ms": parts[0]["ms"]}
        return await run_one(case)

    async def run_one(case):
        fp = FastPath.NONE if args.no_fast_path else classify(case["user"])
        if fp is not FastPath.NONE:
            return {**case, "fast_path": fp.value, "p_yield": 1.0 if fp is FastPath.YIELD else 0.0,
                    "pred": "needs_response" if fp is FastPath.YIELD else "backchannel", "ms": 0.0}
        async with sem:
            try:
                res = await decider.classify(case["agent"], case["user"])
            except Exception as e:
                return {**case, "fast_path": "none", "error": repr(e), "p_yield": None, "pred": "error", "ms": None}
        return {**case, "fast_path": "none", "p_yield": yield_probability(res.probs), "pred": res.label,
                "ms": res.latency_ms, "probs": res.probs, "hard": res.hard_label_only,
                "cache_hit": res.meta.get("cache_hit_tokens")}

    for _ in range(args.runs):
        results += await asyncio.gather(*(run(c) for c in cases))
    await decider.aclose()

    # --- confusion matrix
    conf = Counter((r["label"], r["pred"]) for r in results)
    preds = list(LABELS) + ["error"]
    print(f"\nDecider: {decider.name}  cases: {len(cases)} x {args.runs}  fast path: {not args.no_fast_path}"
          f"  prefix mode: {args.prefix}")
    print("\nconfusion (rows = truth, cols = predicted)")
    print(f"{'':16}" + "".join(f"{p[:12]:>14}" for p in preds))
    for t in LABELS:
        print(f"{t:16}" + "".join(f"{conf[(t, p)]:>14}" for p in preds))
    acc = sum(conf[(label, label)] for label in LABELS) / len(results)
    print(f"\nlabel accuracy: {acc:.1%}")

    # --- latency (decider calls only)
    lat = [r["ms"] for r in results if r.get("ms")]
    if lat:
        print(f"decider latency ms: p50 {pct(lat, 50):.0f}  p90 {pct(lat, 90):.0f}  p95 {pct(lat, 95):.0f}  max {max(lat):.0f}  (n={len(lat)})")
    hits = [r.get("cache_hit") for r in results if r.get("cache_hit") is not None]
    if hits:
        print(f"prefix cache hit tokens: median {statistics.median(hits):.0f}")
    if any(r.get("hard") for r in results):
        print("NOTE: decider returned hard labels only (no logprobs); threshold sweep is not meaningful.")

    # --- threshold sweep on yield / don't-yield
    print("\nthreshold sweep  (FN = real interruption talked over; FP = unnecessary stop)")
    print(f"{'thr':>5} {'FN':>4} {'FN rate':>8} {'FP':>4} {'FP rate':>8}")
    must_yield = [r for r in results if r["label"] in YIELD_LABELS and r["p_yield"] is not None]
    no_yield = [r for r in results if r["label"] not in YIELD_LABELS and r["p_yield"] is not None]
    for thr in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]:
        fn = sum(1 for r in must_yield if r["p_yield"] < thr)
        fp = sum(1 for r in no_yield if r["p_yield"] >= thr)
        mark = "  <- current" if abs(thr - settings.yield_threshold) < 1e-9 else ""
        print(f"{thr:>5.2f} {fn:>4} {fn / max(1, len(must_yield)):>8.1%} {fp:>4} {fp / max(1, len(no_yield)):>8.1%}{mark}")

    print("\nunnecessary stops at current threshold:")
    for r in no_yield:
        if r["p_yield"] >= settings.yield_threshold:
            at = f"  (on prefix {r['yield_prefix']!r})" if r.get("yield_prefix") else ""
            print(f"  [{r['label']}] p_yield={r['p_yield']:.2f}  user={r['user']!r}{at}")

    print("\nfalse negatives at current threshold:")
    for r in must_yield:
        if r["p_yield"] < settings.yield_threshold:
            print(f"  [{r['label']}] p_yield={r['p_yield']:.2f}  user={r['user']!r}  agent={r['agent']!r}")

    out = ROOT / "logs" / "bench_results.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
    print(f"\nper-case results: {out}")


if __name__ == "__main__":
    asyncio.run(main())
