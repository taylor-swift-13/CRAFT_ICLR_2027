"""Evaluate standalone and composed proofs on one ordered inference archive."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from ..common.state import MAX_INVARIANTS_PER_RESPONSE, dedup_normalized
from ..inference import InferenceFramework, MockRolloutProvider
from ..reward.annotate import build_annotated


def pool_id(source_sha256, rollouts):
    """Bind an ordered response pool to the exact program."""
    data = json.dumps([source_sha256, rollouts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def pass_at_k(verdicts, k):
    if not 1 <= k <= len(verdicts) or any(type(v) is not bool for v in verdicts[:k]):
        raise ValueError(f"Incomplete standalone verdicts at k={k}")
    return any(verdicts[:k])


def evaluate_program(source, rollouts, ks):
    """Judge each raw response independently, then replay each composed prefix."""
    if len(rollouts) < max(ks) or any(
        not isinstance(group, list) or len(group) > MAX_INVARIANTS_PER_RESPONSE
        or any(not isinstance(clause, str) for clause in group)
        for group in rollouts
    ):
        raise ValueError("Invalid response group or insufficient saved responses")
    provider = MockRolloutProvider(rollouts)
    framework = InferenceFramework(source, rollout_provider=provider, n_rollouts=max(ks))
    standalone = []
    for clauses in rollouts[:max(ks)]:
        code = build_annotated(framework.original_prog, dedup_normalized(clauses))
        standalone.append(framework._verify(code))
    results = {}
    for k in ks:
        passed = pass_at_k(standalone, k)
        framework.n_rollouts = k
        composed = framework.run().verified
        if not isinstance(composed, bool):
            raise RuntimeError(f"Incomplete composition verdict at k={k}")
        results[k] = passed, composed
    return results


def summarize(archive, ks):
    if not ks or min(ks) < 1 or len(set(ks)) != len(ks):
        raise ValueError("Budgets must be distinct positive integers")
    population = Counter()
    counts = {name: {str(k): Counter() for k in ks} for name in ("pass_counts", "compose")}
    pools = {}
    with archive.open() as handle:
        for line in handle:
            row = json.loads(line)
            path = Path(row["input"]).resolve()
            source = path.read_text()
            digest = hashlib.sha256(source.encode()).hexdigest()
            if row.get("source_sha256") != digest:
                raise ValueError(f"Missing or mismatched source digest for {path}. Regenerate predictions.")
            if str(path) in pools or row["n_rollouts"] != len(row["rollouts"]):
                raise ValueError(f"Duplicate task or incomplete response pool for {path}")
            pools[str(path)] = pool_id(digest, row["rollouts"])
            suite = path.parent.name
            results = evaluate_program(source, row["rollouts"], ks)
            for group in {suite, "all"}:
                population[group] += 1
                for k, (passed, composed) in results.items():
                    counts["pass_counts"][str(k)][group] += passed
                    counts["compose"][str(k)][group] += composed
    if not pools:
        raise ValueError("Empty inference archive")
    settings = [os.getenv("CRAFT_WP_" + key, os.getenv("LOOPGYM_WP_" + key, default))
                for key, default in (("TIMEOUT", "5"), ("PAR", "8"), ("PROVERS", "alt-ergo,z3"))]
    rates = {f"{metric}@{k}": counts[name][str(k)]["all"] / len(pools)
             for metric, name in (("pass", "pass_counts"), ("compose", "compose")) for k in ks}
    return {"schema_version": 3, "population": population, "pass_rows": len(pools),
            "ks": list(ks), "wp_settings": settings, "rates": rates, "pool_ids": pools, **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--output", type=Path, help="Save full counts and pool identifiers")
    args = parser.parse_args()
    summary = summarize(args.predictions, args.ks)
    if args.output:
        with args.output.open("x") as handle:
            json.dump(summary, handle, indent=2)
    for name, rate in summary["rates"].items():
        print(f"{name}: {rate:.2%}")


if __name__ == "__main__":
    main()
