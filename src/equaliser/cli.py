"""Command line entry point.

    equaliser list
    equaliser run --model fixture
    equaliser run --model gpt-x --endpoint https://.../v1/chat/completions
    equaliser verify reports/<stamp>.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from typing import List, Optional, Sequence

import json as _json

from . import __version__
from .cache import ResponseCache, clear_cache
from .compare import ComparisonError, compare_reports, render_comparison
from .contamination import contamination_scan
from .execution import Tracer
from .models import FixtureModel, ModelError, OpenAICompatibleModel
from .registry import all_tasks, resolve
from .report import write_report
from .runner import build_fixture_model, run_tasks


PROVIDERS = {
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}


def _resolve_endpoint(args):
    if args.endpoint:
        return args.endpoint
    if args.provider:
        return PROVIDERS[args.provider][0]
    return "https://api.openai.com/v1/chat/completions"


def _resolve_key_env(args):
    if args.api_key_env:
        return args.api_key_env
    if args.provider:
        return PROVIDERS[args.provider][1]
    return "EQUALISER_API_KEY"


def _build_model(args) -> object:
    if args.model == "fixture" or args.model is None:
        return None  # built once the task list is known
    return OpenAICompatibleModel(
        model=args.model,
        endpoint=_resolve_endpoint(args),
        api_key_env=_resolve_key_env(args),
        api_key_file=args.api_key_file,
    )


def cmd_list(args) -> int:
    tasks = all_tasks()
    width = max(len(t.name) for t in tasks)
    print("%-*s  %-6s  %s" % (width, "task", "items", "paper"))
    for t in tasks:
        print("%-*s  %-6d  %s" % (width, t.name, len(t.examples()), t.paper.title))
    print("\n%d tasks" % len(tasks))
    return 0


def cmd_run(args) -> int:
    tasks = resolve(args.tasks)
    model = _build_model(args)
    if model is None:
        model = build_fixture_model(tasks)
    cache = None
    if not args.no_cache and not getattr(model, "is_fixture", False):
        cache = ResponseCache(args.cache_dir)
    tracer = Tracer(args.trace) if args.trace else None
    command = "equaliser run --model %s" % args.model
    if args.provider:
        command += " --provider %s" % args.provider
    if args.tasks:
        command += " --tasks %s" % ",".join(args.tasks)
    if args.limit:
        command += " --limit %d" % args.limit
    if args.seed:
        command += " --seed %d" % args.seed
    try:
        run = run_tasks(
            tasks,
            model,
            limit=args.limit,
            seed=args.seed,
            command=command,
            workers=args.workers,
            cache=cache,
            tracer=tracer,
            retries=args.retries,
        )
    except ModelError as exc:
        print("equaliser: model error: %s" % exc, file=sys.stderr)
        return 2
    if args.contamination:
        corpus = open(args.contamination, "r", encoding="utf-8", errors="replace").read()
        items = []
        for task in tasks:
            for example in task.examples():
                items.append((task.name + ":" + example.id, task.prompt(example) + " " + example.input))
        run.manifest["contamination"] = contamination_scan(items, corpus, n=args.contamination_ngram)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + str(run.manifest["model"]).replace("/", "_")
    paths = write_report(run, args.out, stamp)
    if run.fixture:
        print("NOTE: fixture run — these numbers prove the harness, not a model.\n")
    for r in run.results:
        iv = r.extra.get("interval") or {}
        print(
            "%-20s n=%-4d %-8s 95%% CI [%s, %s]"
            % (
                r.task,
                r.n,
                "%.4f" % r.score,
                "%.3f" % iv.get("ci_low", 0.0),
                "%.3f" % iv.get("ci_high", 0.0),
            )
        )
    print("\nmarkdown: %s\njson:     %s" % (paths["markdown"], paths["json"]))
    return 0


def cmd_compare(args) -> int:
    with open(args.report_a, "r", encoding="utf-8") as fh:
        report_a = _json.load(fh)
    with open(args.report_b, "r", encoding="utf-8") as fh:
        report_b = _json.load(fh)
    try:
        result = compare_reports(
            report_a,
            report_b,
            label_a=args.label_a,
            label_b=args.label_b,
            iterations=args.iterations,
            seed=args.seed,
        )
    except ComparisonError as exc:
        print("equaliser: %s" % exc, file=sys.stderr)
        return 2
    print(render_comparison(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            _json.dump(result, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("\njson: %s" % args.out)
    return 0


def cmd_cache(args) -> int:
    if args.action == "clear":
        removed = clear_cache(args.cache_dir)
        print("removed %d cache entries from %s" % (removed, args.cache_dir))
    else:
        entries = 0
        import os as _os

        for _dirpath, _dirnames, filenames in _os.walk(args.cache_dir):
            entries += sum(1 for name in filenames if name.endswith(".json"))
        print("%d cache entries in %s" % (entries, args.cache_dir))
    return 0


def cmd_verify(args) -> int:
    with open(args.report, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    manifest = payload.get("manifest", {})
    tasks = resolve(manifest.get("tasks", []))
    if manifest.get("is_fixture"):
        model = build_fixture_model(tasks)
        cache = None
    else:
        # A report from a real model is replayed from the response cache. If any
        # entry is missing the adapter raises and this exits non-zero: a partial
        # replay must never be reported as a pass.
        model = OpenAICompatibleModel(
            model=str(manifest.get("model")),
            endpoint=str(manifest.get("endpoint") or ""),
            api_key_file=None,
        )
        cache = ResponseCache(args.cache_dir)
    run = run_tasks(
        tasks,
        model,
        limit=manifest.get("limit"),
        seed=manifest.get("seed", 0),
        workers=manifest.get("workers", 1),
        cache=cache,
    )
    recorded = {r["task"]: r["score"] for r in payload.get("results", [])}
    ok = True
    for r in run.results:
        want = recorded.get(r.task)
        match = want is not None and abs(want - r.score) < 1e-12
        ok = ok and match
        print("%-20s recorded=%s recomputed=%.6f %s" % (r.task, want, r.score, "OK" if match else "MISMATCH"))
    if run.manifest["config_hash"] != manifest.get("config_hash"):
        print("config hash differs: recorded=%s recomputed=%s" % (manifest.get("config_hash"), run.manifest["config_hash"]))
        ok = False
    print("\n%s" % ("PASS — report reproduces exactly" if ok else "FAIL — report does not reproduce"))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="equaliser", description="Equaliser, a research-grade frontier evaluation harness.")
    p.add_argument("--version", action="version", version="equaliser %s" % __version__)
    sub = p.add_subparsers(dest="command")

    lp = sub.add_parser("list", help="list registered paper tasks")
    lp.set_defaults(func=cmd_list)

    rp = sub.add_parser("run", help="run tasks against a model")
    rp.add_argument("--tasks", nargs="*", default=None, help="task names (default: all)")
    rp.add_argument("--model", default="fixture", help="'fixture' (default, offline) or a model name")
    rp.add_argument("--provider", choices=sorted(PROVIDERS), default=None,
                    help="preset endpoint and key variable for a known provider")
    rp.add_argument("--endpoint", default=None)
    rp.add_argument("--api-key-env", default=None)
    rp.add_argument("--api-key-file", default=None, help="read the credential from this file")
    rp.add_argument("--limit", type=int, default=None, help="cap items per task (smoke runs)")
    rp.add_argument("--seed", type=int, default=0, help="seed for bootstrap resampling")
    rp.add_argument("--out", default="reports", help="report directory")
    rp.add_argument("--workers", "-j", type=int, default=8, help="concurrent generations (default 8)")
    rp.add_argument("--retries", type=int, default=2, help="retries per generation on ModelError")
    rp.add_argument("--cache-dir", default=".equaliser-cache", help="response cache directory")
    rp.add_argument("--no-cache", action="store_true", help="disable the response cache")
    rp.add_argument("--trace", default=None, help="write a per-generation JSONL trace here")
    rp.add_argument("--contamination", default=None, help="reference corpus to scan for n-gram overlap")
    rp.add_argument("--contamination-ngram", type=int, default=13, help="n-gram size for the scan")
    rp.set_defaults(func=cmd_run)

    vp = sub.add_parser("verify", help="replay a fixture report and confirm it reproduces")
    vp.add_argument("report", help="path to the JSON report")
    vp.add_argument("--cache-dir", default=".equaliser-cache", help="cache used to replay a real-model report")
    vp.set_defaults(func=cmd_verify)

    cp = sub.add_parser("compare", help="compare two reports with paired inference and Holm correction")
    cp.add_argument("report_a", help="baseline report JSON")
    cp.add_argument("report_b", help="challenger report JSON")
    cp.add_argument("--label-a", default=None)
    cp.add_argument("--label-b", default=None)
    cp.add_argument("--iterations", type=int, default=10_000)
    cp.add_argument("--seed", type=int, default=0)
    cp.add_argument("--out", default=None, help="write the comparison JSON here")
    cp.set_defaults(func=cmd_compare)

    cp2 = sub.add_parser("cache", help="inspect or clear the response cache")
    cp2.add_argument("action", choices=["info", "clear"])
    cp2.add_argument("--cache-dir", default=".equaliser-cache")
    cp2.set_defaults(func=cmd_cache)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
