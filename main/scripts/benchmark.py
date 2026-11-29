"""Benchmark the private probe Space on real pages (feasibility gates G1/G3/G4).

Sends pages in chunks to the Space's `/colorize_pages` endpoint, saves every output,
and writes results.json + summary.md with measured per-page GPU time and a daily
forecast against the ZeroGPU quota. Every call spends your ZeroGPU quota.

The Space-side `gpu_function_seconds` is a lower bound on the charged time. Note your
remaining quota on https://huggingface.co/settings/billing before and after a run, and
record the difference with --quota-used-minutes for the authoritative number.

Usage:
    uv run python -m main.scripts.benchmark \
        --pages manga_testing/series_a/chapter_01 \
        --refs manga_testing/series_a/refs \
        --limit 8 --chunk-size 4 --steps 10 --top-k 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
DAILY_QUOTA_SECONDS = 40 * 60  # HF PRO included ZeroGPU quota, `large` size
CREDIT_DOLLARS_PER_MINUTE = 0.10  # $1 per 10 minutes beyond the included quota


def natural_key(path: Path) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def collect_images(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            files += sorted((f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS), key=natural_key)
        elif p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return files


def chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def forecast(per_page: float) -> dict:
    out = {"gpu_seconds_per_page": round(per_page, 2)}
    out["pages_within_daily_quota"] = int(DAILY_QUOTA_SECONDS // per_page) if per_page > 0 else None
    for n in (100, 200):
        need_min = n * per_page / 60
        over = max(0.0, need_min - DAILY_QUOTA_SECONDS / 60)
        out[f"{n}_pages"] = {
            "gpu_minutes": round(need_min, 1),
            "minutes_over_quota": round(over, 1),
            "credit_cost_usd": round(over * CREDIT_DOLLARS_PER_MINUTE, 2),
        }
    return out


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", default=os.environ.get("HF_SPACE_ID"), help="e.g. user/manga-colorization-probe")
    parser.add_argument("--pages", nargs="+", type=Path, required=True, help="page files or folders (natural order)")
    parser.add_argument("--refs", nargs="*", type=Path, default=[], help="colored reference files or folders")
    parser.add_argument("--limit", type=int, default=4, help="max pages to send (default 4, to protect quota)")
    parser.add_argument("--chunk-size", type=int, default=4, help="pages per GPU call")
    parser.add_argument("--style", default="shadow", choices=["shadow", "line"])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--chain",
        action="store_true",
        help="send the previous chunk's colorized pages as a separate chain pool (what the app does)",
    )
    parser.add_argument("--chain-top-k", type=int, default=1, help="chain refs per quadrant")
    parser.add_argument("--skin", nargs="*", type=Path, default=[], help="skin reference files or folders")
    parser.add_argument("--skin-top-k", type=int, default=1, help="skin refs per quadrant (with --skin)")
    parser.add_argument(
        "--no-reference-tiles", action="store_true", help="don't offer 3x3 half-size crops of each reference"
    )
    parser.add_argument(
        "--no-palette-guard", action="store_true", help="keep stray green/cyan/blue on characters"
    )
    parser.add_argument("--no-skin-hints", action="store_true", help="no skin color hints (the worker sends them)")
    parser.add_argument("--no-detail", action="store_true", help="skip the original-detail variant")
    parser.add_argument("--color-preset", default="subtle", help="CPU color boost on the Space: off/subtle/medium")
    parser.add_argument("--library-top-k", type=int, default=2, help="extra refs per quadrant from the color library")
    parser.add_argument(
        "--library-sets", nargs="*", help="library set names (default: scenes with refs, scenes+people without)"
    )
    parser.add_argument("--background-pass", action="store_true", help="two-pass: library-only backgrounds")
    parser.add_argument(
        "--super-resolution", action="store_true", help="run Cobra's guided SR (only sharpens the raw output)"
    )
    parser.add_argument("--quota-used-minutes", type=float, help="quota used per HF billing page, if you measured it")
    parser.add_argument("--out", type=Path, help="default output/benchmarks/<timestamp>")
    args = parser.parse_args()

    if not args.space:
        raise SystemExit("Pass --space or set HF_SPACE_ID in .env")
    from gradio_client import Client, handle_file  # local dev dependency only

    pages = collect_images(args.pages)[: args.limit]
    refs = collect_images(args.refs)
    skin = collect_images(args.skin)
    if args.library_sets is None:
        args.library_sets = ["scenes"] if refs else ["scenes", "people"]
    if not pages or not (refs or (args.library_top_k and args.library_sets)):
        raise SystemExit(f"Found {len(pages)} pages and {len(refs)} references; need pages and refs or the library.")

    out = args.out or Path("output/benchmarks") / datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / "colored").mkdir(parents=True, exist_ok=True)
    print(f"{len(pages)} pages, {len(refs)} refs -> {args.space}; outputs in {out}")

    from huggingface_hub import get_token

    from main import auth

    api_key = auth.internal_key()
    if not api_key:
        raise SystemExit("Set APP_PASSWORD in .env (same as the Space secret); the probe API needs it")
    client = Client(args.space, hf_token=os.environ.get("HF_TOKEN") or get_token(), verbose=False)
    calls, failures = [], []
    chain_refs: list[Path] = []
    run_started = time.time()

    for i, chunk in enumerate(chunks(pages, args.chunk_size)):
        t0 = time.time()
        try:
            files, report_json = client.predict(
                [handle_file(str(p)) for p in chunk],
                [handle_file(str(r)) for r in refs],
                args.style,
                args.steps,
                args.top_k,
                args.seed,
                not args.no_detail,
                args.color_preset,
                args.library_top_k,
                args.library_sets,
                args.background_pass,
                args.super_resolution,
                [handle_file(str(r)) for r in chain_refs],
                args.chain_top_k,
                [handle_file(str(s)) for s in skin],
                args.skin_top_k,
                not args.no_reference_tiles,
                not args.no_palette_guard,
                [],  # hint_files
                not args.no_skin_hints,
                api_key,
                api_name="/colorize_pages",
            )
        except Exception as exc:  # keep going; failures are part of the measurement
            failures.append({"chunk": i, "pages": [p.name for p in chunk], "error": repr(exc)[:500]})
            print(f"chunk {i}: FAILED {exc!r}"[:300])
            continue
        report = json.loads(report_json)
        report["client_wall_seconds"] = round(time.time() - t0, 3)
        report["chunk"] = i
        report["reference_count_sent"] = len(refs)
        report["chain_count_sent"] = len(chain_refs)
        report["skin_count_sent"] = len(skin)
        next_chain: list[Path] = []
        calls.append(report)

        for f in files:
            src = Path(f if isinstance(f, str) else f["path"])
            dest = out / "colored" / src.name
            shutil.copy(src, dest)
            if args.chain and dest.stem.endswith("_detail"):
                next_chain.append(dest)  # the final page (source line art + model color)
        print(
            f"chunk {i}: {len(chunk)} pages, gpu {report['gpu_function_seconds']}s, "
            f"queue+acquire {report['queue_and_acquire_seconds']}s, client {report['client_wall_seconds']}s, "
            f"vram {report.get('peak_vram_gb')} GB"
        )
        if args.chain:
            chain_refs = next_chain

    done_pages = sum(c["pages"] for c in calls)
    gpu_total = sum(c["gpu_function_seconds"] for c in calls)
    per_page_samples = [p["timings"]["page_total"] for c in calls for p in c["page_reports"]]
    summary = {
        "space": args.space,
        "params": {
            k: getattr(args, k)
            for k in (
                "style", "steps", "top_k", "seed", "chunk_size", "chain", "chain_top_k",
                "color_preset", "library_top_k", "library_sets", "background_pass", "super_resolution",
            )
        },
        "pages_requested": len(pages),
        "pages_succeeded": done_pages,
        "failed_chunks": failures,
        "gpu_function_seconds_total": round(gpu_total, 2),
        "queue_and_acquire_seconds_total": round(sum(c["queue_and_acquire_seconds"] for c in calls), 2),
        "client_wall_seconds_total": round(time.time() - run_started, 2),
        "page_seconds_median": round(statistics.median(per_page_samples), 2) if per_page_samples else None,
        "peak_vram_gb": max((c.get("peak_vram_gb") or 0) for c in calls) if calls else None,
        "gpu_name": calls[0].get("gpu_name") if calls else None,
    }
    if done_pages:
        summary["forecast_from_gpu_function_time (lower bound)"] = forecast(gpu_total / done_pages)
    if args.quota_used_minutes and done_pages:
        summary["forecast_from_billing_quota (authoritative)"] = forecast(args.quota_used_minutes * 60 / done_pages)

    (out / "results.json").write_text(json.dumps({"summary": summary, "calls": calls}, indent=2))
    lines = ["# Benchmark summary", "", "```json", json.dumps(summary, indent=2), "```", ""]
    lines += [
        "Review checklist (fill in by eye):",
        "- [ ] Character hair/eye/skin colors match the references",
        "- [ ] Same character keeps the same colors across pages",
        "- [ ] Text and speech bubbles readable; line art intact",
        "- [ ] No blotches/bleed in dark screentone areas",
        "- [ ] Raw vs `_detail` variant: which looks better?",
    ]
    (out / "summary.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
