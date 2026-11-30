"""Offline comparison of ShinkaEvolve's prompt sampler on its sine example.

Run with a ShinkaEvolve environment:
    python shinka_prompt_bench.py /path/to/ShinkaEvolve
"""

import argparse
import ast
import importlib.util
import json
import logging
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np


def benchmark(repo: Path, seeds: int, budget: int):
    sys.path.insert(0, str(repo.resolve()))
    from shinka.database import DatabaseConfig, Program, ProgramDatabase
    from shinka.database.prompt_dbase import (
        SystemPrompt,
        SystemPromptConfig,
        SystemPromptDatabase,
    )

    example = repo / "examples/sine_approx_headless"
    initial = (example / "initial.py").read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "example_evaluator", example / "evaluate.py"
    )
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    point_rng = random.Random(20261129)
    holdout = [point_rng.uniform(-math.pi, math.pi) for _ in range(257)]
    instructions = {
        "scaled": "Append the next odd Taylor term with alternating sign and factorial scaling.",
        "unscaled": "Append the next odd term with alternating sign and unit coefficient.",
    }
    logging.disable(logging.WARNING)

    def trial(seed, epsilon, folder):
        np.random.seed(seed)
        prompts = SystemPromptDatabase(SystemPromptConfig(epsilon=epsilon))
        programs = ProgramDatabase(DatabaseConfig(num_islands=1), embedding_model="")
        order = list(instructions)
        if seed % 2:
            order.reverse()
        for name in order:
            prompts.add(
                SystemPrompt(id=name, prompt_text=instructions[name]), verbose=False
            )
        accepted_scores = []
        records = []
        best_curve = []
        improving_grandchildren = 0
        for generation in range(budget + 1):
            if generation == 0:
                parent, policy, source, degree = None, None, initial, 1
            else:
                parent = programs.get_best_program()
                policy = prompts.sample()
                degree = parent.metadata["degree"] + 2
                expr = next(
                    node.value
                    for node in ast.walk(ast.parse(parent.code))
                    if isinstance(node, ast.Return)
                )
                sign = "-" if degree % 4 == 3 else "+"
                divisor = math.factorial(degree) if policy.id == "scaled" else 1
                source = f"def approximate(x):\n    return {ast.unparse(expr)} {sign} x**{degree} / {divisor}\n"
            path = folder / f"candidate_{seed}_{epsilon}_{generation}.py"
            path.write_text(source, encoding="utf-8")
            metrics, correct, _ = evaluator._evaluate(str(path))
            score = metrics["combined_score"]
            program = Program(
                id=str(generation),
                code=source,
                generation=generation,
                island_idx=0,
                correct=correct,
                combined_score=score,
                parent_id=parent.id if parent else None,
                system_prompt_id=policy.id if policy else None,
                metadata={"degree": degree},
            )
            programs.add(program, verbose=False)
            if correct:
                accepted_scores.append(score)
            if policy:
                # Same midrank as AsyncProgramDatabase.compute_percentile_async
                # after a program is persisted by the runner.
                beats = sum(s < score for s in accepted_scores)
                ties = sum(s == score for s in accepted_scores)
                percentile = (
                    (beats + 0.5 * ties) / len(accepted_scores) if correct else 0.0
                )
                prompts.update_fitness(
                    policy.id,
                    percentile,
                    program_id=program.id,
                    program_score=score,
                    correct=correct,
                )
                records.append((parent.id, policy.id, correct))
                if (
                    correct
                    and score > parent.combined_score
                    and parent.parent_id is not None
                ):
                    grandparent = programs.get(parent.parent_id)
                    improving_grandchildren += int(
                        parent.combined_score > grandparent.combined_score
                    )
            best_curve.append(programs.get_best_program().combined_score)
        best = programs.get_best_program()
        approx = evaluator._load_program(
            str(folder / f"candidate_{seed}_{epsilon}_{best.id}.py")
        ).approximate
        rmse = math.sqrt(
            statistics.mean((approx(x) - math.sin(x)) ** 2 for x in holdout)
        )
        depth = 0
        ancestor = best
        while ancestor.parent_id is not None:
            depth += 1
            ancestor = programs.get(ancestor.parent_id)
        programs.close()
        prompts.close()
        return dict(
            seed=seed,
            epsilon=epsilon,
            score=best.combined_score,
            depth=depth,
            rmse=rmse,
            accepted=sum(x[2] for x in records),
            history=records,
            improving_grandchildren=improving_grandchildren,
            best_curve=best_curve,
        )

    with tempfile.TemporaryDirectory() as tmp:
        for epsilon in [0.0, SystemPromptConfig().epsilon]:
            trials = [trial(seed, epsilon, Path(tmp)) for seed in range(seeds)]
            print(
                json.dumps(
                    dict(
                        epsilon=epsilon,
                        seeds=seeds,
                        proposals_per_seed=budget,
                        mean_score=statistics.mean(r["score"] for r in trials),
                        mean_depth=statistics.mean(r["depth"] for r in trials),
                        mean_heldout_rmse=statistics.mean(r["rmse"] for r in trials),
                        improving_grandchildren=sum(
                            r["improving_grandchildren"] for r in trials
                        ),
                        mean_best_curve=list(
                            map(
                                statistics.mean, zip(*(r["best_curve"] for r in trials))
                            )
                        ),
                        total_valid=sum(r["accepted"] for r in trials),
                        trials=trials,
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    benchmark(args.repo, args.seeds, args.budget)
