"""Unified entry point for MiniAutoOPT research runs.

Example: python main.py --strategy branching --attempts 5
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.baselines import IndependentResearchPipeline, LatestFeedbackPipeline
from src.llm import LLMClient
from src.memory import ResearchMemory
from src.pipeline import BranchingResearchPipeline, ResearchPipeline, save_summary
from src.researcher import Researcher
from src.schemas import ResearchProblem
from src.strategies import BranchingStrategy
from src.validation import validate_grid_size

ROOT = Path(__file__).resolve().parent
STRATEGIES = ("independent", "latest", "sequential", "branching")


def print_attempt(record):
    """Print progress after the pipeline has persisted the record."""
    value = (f"objective={record.verification.objective_value:.10g}"
             if record.status == "verified" else f"error={record.error}")
    mode = (record.feedback or "").split("\n", 1)[0]
    mode = f" | {mode.removeprefix('Search mode: ')}" if mode.startswith("Search mode: ") else ""
    calls = record.api_metadata.get("api_attempts", "?")
    print(f"Attempt {record.attempt_id} | parent={record.parent_id}{mode} | "
          f"{record.status} | {value} | HTTP calls={calls}", flush=True)


def run_research(problem: ResearchProblem, *, strategy="sequential", attempts=5,
                 grid_size=10_001, initial_roots=2, restart_interval=5, top_k=3,
                 max_api_attempts=3, max_rate_wait=60.0, max_completion_tokens=4096,
                 model=None, output_root=None, llm_client=None,
                 on_attempt=None, on_start=None):
    """Run one fresh research session; return (summary, run_directory).

    A caller can inject an LLMClient backed by a mock SDK for offline testing.
    Both strategies use the same numerical modules and budget interface.
    The API settings saved below are those of the actual client.
    """
    if strategy not in STRATEGIES:
        raise ValueError("Unknown search strategy")
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    grid_size = validate_grid_size(grid_size)
    policy = (BranchingStrategy(initial_roots, restart_interval, top_k)
              if strategy == "branching" else None)
    client = llm_client if llm_client is not None else LLMClient(
        model=model, max_attempts=max_api_attempts, max_rate_wait=max_rate_wait,
        max_completion_tokens=max_completion_tokens,
    )
    researcher = Researcher(client)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = Path(output_root if output_root is not None else ROOT / "results" / "research") / run_id
    output.mkdir(parents=True, exist_ok=False)
    memory = ResearchMemory(output / "history.jsonl", problem)
    memory.path.touch(exist_ok=False)
    if policy is not None:
        pipeline = BranchingResearchPipeline(researcher, memory, problem,
                                             grid_size=grid_size, strategy=policy)
    else:
        pipeline_class = {"independent": IndependentResearchPipeline,
                          "latest": LatestFeedbackPipeline,
                          "sequential": ResearchPipeline}[strategy]
        pipeline = pipeline_class(researcher, memory, problem, grid_size=grid_size)
    settings = {
        "run_id": run_id,
        "problem": problem.model_dump(mode="json"),
        "strategy": strategy,
        "strategy_parameters": ({"initial_roots": initial_roots,
                                 "restart_interval": restart_interval, "top_k": top_k}
                                if policy is not None else None),
        "max_attempts": attempts,
        "grid_size": grid_size,
        "model": client.model,
        "max_api_attempts": client.max_attempts,
        "max_rate_wait_seconds_per_attempt": client.max_rate_wait,
        "max_completion_tokens": client.max_completion_tokens,
        "max_http_calls": attempts * client.max_attempts,
    }
    save_summary(settings, output / "run_config.json")
    if on_start is not None:
        on_start(output, settings)
    try:
        summary = pipeline.run(attempts, on_attempt=on_attempt)
    except KeyboardInterrupt:
        # Only completed, persisted attempts can be counted reliably.
        summary = pipeline.summary(attempts, "interrupted")
        summary["unrecorded_inflight_usage_possible"] = True
    summary["run_id"] = run_id
    summary["max_http_calls"] = settings["max_http_calls"]
    summary["model"] = client.model
    save_summary(summary, output / "summary.json")
    return summary, output


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument("--L", type=float, default=10.0)
    parser.add_argument("--N", type=int, default=5)
    parser.add_argument("--objective", choices=["anytime_score", "final_error"], default="anytime_score")
    parser.add_argument("--strategy", choices=STRATEGIES, default="sequential")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--grid-size", type=int, default=10_001)
    parser.add_argument("--initial-roots", type=int, default=2)
    parser.add_argument("--restart-interval", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-api-attempts", type=int, choices=[1, 2, 3], default=3,
                        help="Total HTTP calls per logical attempt, including retries")
    parser.add_argument("--max-rate-wait", type=float, default=60.0,
                        help="Maximum cumulative 429 wait (seconds) per logical attempt")
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--model", default=None, help="Override LLM_MODEL from .env")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "research")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        problem = ResearchProblem(mu=args.mu, L=args.L, N=args.N, objective=args.objective)
        if args.attempts < 1:
            raise ValueError("--attempts must be positive")
        validate_grid_size(args.grid_size)
        if args.strategy == "branching":
            BranchingStrategy(args.initial_roots, args.restart_interval, args.top_k)
        client = LLMClient(model=args.model, max_attempts=args.max_api_attempts,
                           max_rate_wait=args.max_rate_wait,
                           max_completion_tokens=args.max_completion_tokens)
    except ValueError as exc:
        parser.error(str(exc))

    def announce(output, settings):
        print(f"Search strategy: {settings['strategy']}", flush=True)
        print(f"Journal: {output / 'history.jsonl'}", flush=True)
        print(f"Logical attempt budget: {settings['max_attempts']}; "
              f"at most {settings['max_http_calls']} HTTP calls", flush=True)

    summary, output = run_research(
        problem, strategy=args.strategy, attempts=args.attempts, grid_size=args.grid_size,
        initial_roots=args.initial_roots, restart_interval=args.restart_interval,
        top_k=args.top_k, llm_client=client, output_root=args.output_root,
        on_attempt=print_attempt, on_start=announce,
    )
    print("\n=== Research summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory"},
                     indent=2, ensure_ascii=False))
    print(f"Summary: {output / 'summary.json'}")
    if summary["stop_reason"] == "interrupted":
        return 130
    if summary["stop_reason"] != "attempt_budget_reached" or summary["best_attempt_id"] is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
