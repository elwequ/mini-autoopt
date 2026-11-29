"""Reproducible, sequential benchmark for the anytime quadratic problem.

One run per strategy/case/repetition. All raw journals are preserved. Resume
only unstarted jobs; completed and partial sessions are never overwritten.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import platform
import time
from datetime import datetime, timezone

from main import STRATEGIES, run_research, print_attempt
from src.llm import LLMClient
from src.memory import ResearchMemory
from src.pipeline import save_summary, _sum_usage
from src.schemas import ResearchProblem
from src.validation import validate_grid_size
from experiments.run_experiment import run_strategies_for_config

ROOT = Path(__file__).resolve().parents[1]


def parse_case(text):
    try:
        kappa, horizon = text.split(":")
        return ResearchProblem(mu=1.0, L=float(kappa), N=int(horizon),
                               objective="anytime_score").model_dump(mode="json")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use kappa:N, with kappa>1 and N>=1") from exc


def make_plan(cases, strategies, repeats, seed):
    """Shuffle strategy order within each case/repetition block."""
    rng = random.Random(seed)
    plan = []
    for case_id, problem in enumerate(cases, 1):
        for repeat in range(1, repeats + 1):
            order = list(strategies)
            rng.shuffle(order)
            for strategy in order:
                plan.append(dict(job_id=f"job_{len(plan)+1:03d}", case_id=case_id,
                                 repeat=repeat, strategy=strategy, problem=problem))
    return plan


def write_csv(path, rows, fields):
    """Atomic export; JSON-encode arrays and keep unknown values blank."""
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False, allow_nan=False)
                             if isinstance(row.get(key), (dict, list)) else row.get(key)
                             for key in fields})
    temporary.replace(path)


RUN_FIELDS = ["job_id", "case_id", "repeat", "strategy", "mu", "L", "N", "objective",
              "run_id", "run_path", "model", "max_attempts", "attempts", "complete",
              "stop_reason", "verified", "rejected", "failed", "best_attempt_id",
              "best_objective", "best_final_error", "best_steps", "first_objective",
              "api_attempts", "known_api_attempts", "total_tokens", "known_total_tokens",
              "records_with_unknown_total_tokens", "rate_limit_wait_seconds", "api_runtime_seconds"]
ATTEMPT_FIELDS = ["job_id", "case_id", "repeat", "strategy", "mu", "L", "N", "objective",
                  "run_id", "run_path", "attempt_id", "parent_id", "status", "mode",
                  "title", "reasoning", "steps", "grid_objective", "verified_objective",
                  "final_error", "anytime_score", "worst_iteration", "prefix_errors",
                  "optimal_errors", "error_ratios", "best_so_far", "max_relative_difference",
                  "api_attempts", "total_tokens", "known_total_tokens", "runtime",
                  "rate_limit_wait_seconds", "error_stage", "error"]


def session_directory(output, job):
    matches = sorted((output / "runs" / job["job_id"]).glob("*/run_config.json"))
    if len(matches) > 1:
        raise ValueError(f"Multiple sessions for {job['job_id']}; refusing to select one")
    return matches[0].parent if matches else None


def export_results(output, config):
    """Rebuild tidy data from persisted journals and summaries; no API calls."""
    run_rows, attempt_rows = [], []
    for job in config["plan"]:
        session = session_directory(output, job)
        if session is None:
            continue
        problem = ResearchProblem.model_validate(job["problem"])
        memory = ResearchMemory(session / "history.jsonl", problem)
        records = memory.records
        summary_file = session / "summary.json"
        summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
        base = {k: job[k] for k in ("job_id", "case_id", "repeat", "strategy")}
        base.update(job["problem"], run_id=session.name,
                    run_path=str(session.relative_to(output)))
        incumbent = None
        for record in records:
            result, check = record.result, record.verification
            value = check.objective_value if record.status == "verified" else None
            if value is not None:
                incumbent = value if incumbent is None else min(incumbent, value)
            mode = (record.feedback or "").split("\n", 1)[0]
            mode = mode.removeprefix("Search mode: ") if mode.startswith("Search mode: ") else (
                "root" if record.parent_id is None else "refine")
            hypothesis = record.hypothesis
            metadata = record.api_metadata
            attempt_rows.append(dict(base, attempt_id=record.attempt_id, parent_id=record.parent_id,
                status=record.status, mode=mode, title=hypothesis.title if hypothesis else None,
                reasoning=hypothesis.reasoning if hypothesis else None,
                steps=hypothesis.steps if hypothesis else (record.raw_hypothesis or {}).get("steps"),
                grid_objective=result.objective_value if result else None, verified_objective=value,
                final_error=check.final_error if check else None, anytime_score=check.anytime_score if check else None,
                worst_iteration=check.worst_iteration if check else None,
                prefix_errors=check.prefix_errors if check else None,
                optimal_errors=check.optimal_errors if check else None,
                error_ratios=check.error_ratios if check else None,
                max_relative_difference=check.max_relative_difference if check else None,
                best_so_far=incumbent, api_attempts=metadata.get("api_attempts"),
                total_tokens=metadata.get("total_tokens"), known_total_tokens=metadata.get("known_total_tokens"),
                runtime=metadata.get("runtime"), rate_limit_wait_seconds=metadata.get("rate_limit_wait_seconds"),
                error_stage=record.error_stage, error=record.error))
        best = memory.best_record()
        counts = {status: sum(r.status == status for r in records)
                  for status in ("verified", "rejected", "failed")}
        first = records[0] if records else None
        row = dict(base, model=config["model"], max_attempts=config["attempts"],
                   attempts=len(records), complete=(len(records) == config["attempts"] and
                         summary.get("stop_reason") == "attempt_budget_reached"),
                   stop_reason=summary.get("stop_reason", "missing_summary"), **counts,
                   best_attempt_id=best.attempt_id if best else None,
                   best_objective=incumbent, best_final_error=best.verification.final_error if best else None,
                   best_steps=best.hypothesis.steps if best else None,
                   first_objective=first.verification.objective_value if first and first.status == "verified" else None)
        row.update({field: summary.get(field) for field in RUN_FIELDS if field not in row})
        # Raw journals also preserve costs when a crash prevents summary creation.
        for field in ("api_attempts", "total_tokens"):
            total, known, missing = _sum_usage(records, field)
            row[field], row[f"known_{field}"] = total, known
            if field == "total_tokens":
                row["records_with_unknown_total_tokens"] = missing
        for key, metadata_key in (("rate_limit_wait_seconds", "rate_limit_wait_seconds"),
                                  ("api_runtime_seconds", "runtime")):
            row[key] = sum(r.api_metadata.get(metadata_key, 0.0) or 0.0 for r in records)
        run_rows.append(row)
    write_csv(output / "runs.csv", run_rows, RUN_FIELDS)
    write_csv(output / "attempts.csv", attempt_rows, ATTEMPT_FIELDS)
    save_summary({"planned_runs": len(config["plan"]), "started_runs": len(run_rows),
                  "complete_runs": sum(r["complete"] for r in run_rows),
                  "runs_with_verified_candidate": sum(r["best_objective"] is not None for r in run_rows)},
                 output / "progress.json")
    return run_rows, attempt_rows


def numerical_baselines(output, config):
    """Compute each case once, preserving full numerical budgets and steps."""
    rows = []
    directory = output / "numerical"
    directory.mkdir(exist_ok=True)
    for case_id, p in enumerate(config["cases"], 1):
        path = directory / f"case_{case_id:02d}.json"
        if path.exists():
            values = json.loads(path.read_text(encoding="utf-8"))["rows"]
        else:
            values = run_strategies_for_config(p["mu"], p["L"], p["N"],
                         grid_size=config["grid_size"], random_trials=config["random_trials"],
                         seed=config["seed"], powell_maxfev=config["powell_maxfev"])
            save_summary({"rows": values}, path)
        rows.extend(dict(case_id=case_id, **value) for value in values)
    write_csv(output / "numerical_baselines.csv", rows, list(rows[0]))
    save_summary({"rows": rows}, output / "numerical_baselines.json")
    return rows


def software_versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "pydantic", "openai", "python-dotenv", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_fingerprint():
    files = [ROOT / "main.py", ROOT / "prompts" / "researcher.txt", Path(__file__).resolve(),
             ROOT / "experiments" / "run_experiment.py",
             *(ROOT / "src" / f"{name}.py" for name in ("baselines", "evaluator", "llm",
                 "memory", "optimizer", "pipeline", "researcher", "schemas", "strategies",
                 "validation", "verifier"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run_benchmark(output, config, client, *, pause=0.0, run=run_research):
    """Continue unstarted jobs only. Stop on provider errors or interruption."""
    try:
        for job in config["plan"]:
            if session_directory(output, job) is not None:
                continue
            print(f"\n{job['job_id']} | case={job['case_id']} | repeat={job['repeat']} | {job['strategy']}", flush=True)
            summary, _ = run(ResearchProblem.model_validate(job["problem"]),
                strategy=job["strategy"], attempts=config["attempts"], grid_size=config["grid_size"],
                llm_client=client, output_root=output / "runs" / job["job_id"], on_attempt=print_attempt,
                **config.get("strategy_parameters", {}))
            export_results(output, config)
            if summary["stop_reason"] != "attempt_budget_reached":
                print(f"Benchmark paused: {summary['stop_reason']}. Partial run retained.", flush=True)
                return 130 if summary["stop_reason"] == "interrupted" else 1
            if pause:
                time.sleep(pause)
        return 0
    finally:
        export_results(output, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or existing benchmark directory")
    parser.add_argument("--cases", nargs="+", type=parse_case, default=[parse_case("10:5")])
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42, help="Job order and numerical RNG, not model sampling")
    parser.add_argument("--grid-size", type=int, default=10001)
    parser.add_argument("--random-trials", type=int, default=300)
    parser.add_argument("--powell-maxfev", type=int, default=1500)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--pause", type=float, default=10.0, help="Seconds between sessions")
    parser.add_argument("--resume", action="store_true", help="Use saved protocol; skip any started session")
    parser.add_argument("--export-only", action="store_true", help="Rebuild CSVs offline")
    parser.add_argument("--numerical-only", action="store_true", help="Prepare protocol and numerical results, no API calls")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    config_path = output / "benchmark_config.json"
    if args.resume or args.export_only:
        if not config_path.exists():
            parser.error("Saved benchmark_config.json not found")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if args.export_only:
            export_results(output, config)
            return 0
        if config["code_sha256"] != code_fingerprint():
            parser.error("Source code changed; use a new benchmark directory for comparability")
    else:
        if output.exists():
            parser.error("Output directory already exists; choose a new directory or --resume")
        if (min(args.repeats, args.attempts, args.powell_maxfev, args.max_completion_tokens) < 1
                or args.random_trials < 0 or len(set(args.strategies)) != len(args.strategies)
                or len({(p['L'], p['N']) for p in args.cases}) != len(args.cases)):
            parser.error("Invalid budget or duplicate strategy/case")
        validate_grid_size(args.grid_size)
        # dotenv is already a dependency of the project; no API call here.
        from dotenv import load_dotenv
        import os
        load_dotenv(ROOT / ".env")
        config = dict(created_at=datetime.now(timezone.utc).isoformat(), cases=args.cases,
                      strategies=args.strategies, repeats=args.repeats, attempts=args.attempts,
                      seed=args.seed, grid_size=args.grid_size, random_trials=args.random_trials,
                      powell_maxfev=args.powell_maxfev, max_completion_tokens=args.max_completion_tokens,
                      max_api_attempts=3, max_rate_wait=60.0,
                      strategy_parameters={"initial_roots": 2, "restart_interval": 5, "top_k": 3},
                      model=os.getenv("LLM_MODEL") or "openai/gpt-oss-120b",
                      code_sha256=code_fingerprint(), software_versions=software_versions(),
                      plan=make_plan(args.cases, args.strategies, args.repeats, args.seed))
        output.mkdir(parents=True, exist_ok=False)
        save_summary(config, config_path)
    if not 0 <= args.pause < float("inf"):
        parser.error("--pause must be finite and nonnegative")
    print(f"Benchmark: {output}\nPlanned logical attempts: {len(config['plan']) * config['attempts']}", flush=True)
    numerical_baselines(output, config)
    export_results(output, config)
    if args.numerical_only:
        return 0
    client = LLMClient(model=config["model"], max_attempts=config["max_api_attempts"],
                       max_rate_wait=config["max_rate_wait"], max_completion_tokens=config["max_completion_tokens"])
    try:
        return run_benchmark(output, config, client, pause=args.pause)
    except KeyboardInterrupt:
        print("Interrupted. Previously saved results are intact.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
