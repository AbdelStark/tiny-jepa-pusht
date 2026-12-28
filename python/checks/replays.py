"""Regenerate the public simulator traces using only shipped tasks and graphs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from jepa_pusht import motion, registry
from jepa_pusht.bundle import validate_tasks
from jepa_pusht.evaluate import task_seed
from jepa_pusht.format import load
from jepa_pusht.native import NativeModel, NativeSim
from jepa_pusht.provenance import read_json, resolve_output, resolve_root, write_json
from jepa_pusht.records import exact


def replay(root: Path, *, write: bool) -> None:
    tasks = validate_tasks(read_json(root / "web/tasks.json"))
    rows = [dict(id=t["id"], goal=t["goal"][:5]) for t in tasks]
    for name, graph, counts in (
        ("primary", motion.GRAPH, [31, 70]),
        ("v1", registry.GRAPH, [19, 82]),
    ):
        hits = plans = 0
        with NativeModel(load(root / graph)) as model, NativeSim() as sim:
            for task, row in zip(tasks, rows, strict=True):
                state = np.array(task["start"])
                goal = np.array(task["goal"])
                target = sim.render(goal, 64)
                sim.set_state(state)
                states = [state[:5].round(5).tolist()]
                hashes = []
                for i in range(2):
                    seed = task_seed(42, *divmod(task["id"], 1000), i)
                    plan, actions = model.plan(sim.render(state, 64), target, seed)
                    hashes.append(plan.hash)
                    for action in actions:
                        sim.step(action)
                        state = sim.state
                        states.append(state[:5].round(5).tolist())
                        hit = sim.success(state, goal)
                        if hit:
                            break
                    if hit:
                        break
                row[name] = dict(states=states, hashes=hashes, hit=bool(hit))
                hits += int(hit)
                plans += len(hashes)
        exact([hits, plans], counts, "simulation")
        print(name, hits, "of", len(tasks), "goals,", plans, "native plans")
    path = resolve_output(root, "web/replays.json")
    record = dict(schema=1, kind="demo_replays", rows=rows)
    if write:
        write_json(path, record)
    else:
        exact(read_json(path), record, "replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    replay(resolve_root(Path.cwd()), write=parser.parse_args().write)
