"""policy_eval: a deterministic evaluation gate for recorded policy episodes.

Built by Siva Dheeraj as a small, working companion to his application to
Provision Labs (Research Engineer). It scores recorded policy episodes and
gates a policy on success and safety thresholds, the same way an evals team
decides whether a trained policy is ready to look at closer.

An episode is a plain JSON object, so the harness works with logs from any
stack:

    {
      "episode_id": "ep-001",
      "modality": "rgb",
      "steps": 148,
      "success": true,
      "violations": []
    }

Usage:
    python policy_eval.py fixtures/episodes.json
"""

from __future__ import annotations

import json
import sys

REQUIRED_FIELDS = ("episode_id", "modality", "steps", "success", "violations")


def load_episodes(path):
    """Load a list of episode dicts from a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("episodes file must contain a JSON list")
    for ep in data:
        validate_episode(ep)
    return data


def validate_episode(ep):
    """Raise ValueError unless ep has every required field with the right type."""
    if not isinstance(ep, dict):
        raise ValueError("episode must be an object")
    for field in REQUIRED_FIELDS:
        if field not in ep:
            raise ValueError(f"episode missing required field: {field}")
    if not isinstance(ep["steps"], int) or ep["steps"] < 0:
        raise ValueError("steps must be a non-negative int")
    if not isinstance(ep["success"], bool):
        raise ValueError("success must be a bool")
    if not isinstance(ep["violations"], list):
        raise ValueError("violations must be a list")


def success_rate(episodes):
    """Fraction of episodes that succeeded. Empty input rates 0.0."""
    if not episodes:
        return 0.0
    return sum(1 for ep in episodes if ep["success"]) / len(episodes)


def mean_horizon(episodes):
    """Mean episode length in steps. Empty input gives 0.0."""
    if not episodes:
        return 0.0
    return sum(ep["steps"] for ep in episodes) / len(episodes)


def percentile_horizon(episodes, pct):
    """Nearest-rank percentile of episode length. Empty input gives 0."""
    if not episodes:
        return 0
    ordered = sorted(ep["steps"] for ep in episodes)
    rank = max(1, -(-pct * len(ordered) // 100))  # ceiling division
    return ordered[int(rank) - 1]


def violation_stats(episodes):
    """(episodes with at least one violation, total violations)."""
    hit = sum(1 for ep in episodes if ep["violations"])
    total = sum(len(ep["violations"]) for ep in episodes)
    return hit, total


def per_modality(episodes):
    """Metrics broken down by input modality, sorted by modality name."""
    out = {}
    for ep in episodes:
        bucket = out.setdefault(ep["modality"], [])
        bucket.append(ep)
    return {
        name: {
            "episodes": len(group),
            "success_rate": round(success_rate(group), 4),
            "mean_horizon": round(mean_horizon(group), 2),
            "violations": sum(len(ep["violations"]) for ep in group),
        }
        for name, group in sorted(out.items())
    }


def gate(metrics, min_success=0.6, max_violation_rate=0.05):
    """Pass/fail verdict on aggregated metrics, with reasons."""
    reasons = []
    if metrics["success_rate"] < min_success:
        reasons.append(
            f"success_rate {metrics['success_rate']:.3f} below minimum {min_success}"
        )
    if metrics["violation_rate"] > max_violation_rate:
        reasons.append(
            f"violation_rate {metrics['violation_rate']:.3f} above maximum {max_violation_rate}"
        )
    return {"verdict": "fail" if reasons else "pass", "reasons": reasons}


def evaluate(episodes, min_success=0.6, max_violation_rate=0.05):
    """Full deterministic evaluation report for a set of episodes."""
    for ep in episodes:
        validate_episode(ep)
    hit, total_violations = violation_stats(episodes)
    metrics = {
        "episodes": len(episodes),
        "success_rate": round(success_rate(episodes), 4),
        "mean_horizon": round(mean_horizon(episodes), 2),
        "p95_horizon": percentile_horizon(episodes, 95),
        "episodes_with_violations": hit,
        "total_violations": total_violations,
        "violation_rate": round(hit / len(episodes), 4) if episodes else 0.0,
        "per_modality": per_modality(episodes),
    }
    return {
        "metrics": metrics,
        "gate": gate(metrics, min_success, max_violation_rate),
    }


def render_markdown(report):
    """One-screen markdown summary of an evaluation report."""
    m = report["metrics"]
    lines = [
        "# Policy evaluation report",
        "",
        f"- Episodes: {m['episodes']}",
        f"- Success rate: {m['success_rate']:.1%}",
        f"- Mean horizon: {m['mean_horizon']} steps (p95 {m['p95_horizon']})",
        f"- Episodes with violations: {m['episodes_with_violations']}",
        f"- Total violations: {m['total_violations']}",
        "",
        "## Per modality",
        "",
        "| Modality | Episodes | Success | Mean horizon | Violations |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, row in m["per_modality"].items():
        lines.append(
            f"| {name} | {row['episodes']} | {row['success_rate']:.1%} "
            f"| {row['mean_horizon']} | {row['violations']} |"
        )
    lines += ["", f"## Gate: {report['gate']['verdict'].upper()}"]
    for reason in report["gate"]["reasons"]:
        lines.append(f"- {reason}")
    return "\n".join(lines)


def main(argv):
    if len(argv) != 2:
        print("usage: python policy_eval.py EPISODES_JSON", file=sys.stderr)
        return 2
    report = evaluate(load_episodes(argv[1]))
    print(render_markdown(report))
    return 0 if report["gate"]["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
