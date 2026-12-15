"""Run DJI_01 stages in separate processes so their mesh and camera state never leaks."""

import argparse
import os
import subprocess
import sys

from .paths import RESULTS, ROOT, STAGES, workdir

STEPS = {
    "single_building": (
        "scene",
        "identify",
        "locate",
        "layout",
        "segments",
        "atlas",
        "objects",
        "structure",
        "features",
        "plinth",
        "lower_detect",
        "construct",
        "check",
    ),
    "campus": (
        "base",
        "coverage",
        "ground",
        "buildings",
        "classify",
        "wings_export",
        "returns",
        "combine",
        "land",
        "forest",
        "pack",
        "audit",
    ),
    "building_cluster": (
        "survey2",
        "measure",
        "textures",
        "fix_depth",
        "locate2",
        "more",
        "blocks",
        "ancillary",
        "aux_fit",
        "rebuild",
        "auxiliary",
        "pack",
        "audit",
        "test_wings",
    ),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m reconstruction",
        description="运行 DJI_01 建模流程。实际执行会重写所选步骤的同名输出。",
    )
    parser.add_argument("stage", choices=[*STEPS, "all"])
    parser.add_argument("--plan", action="store_true", help="仅列出步骤和结果路径")
    parser.add_argument("--compare", action="store_true", help="在单栋阶段追加与旧版模型的对比页")
    parser.add_argument("--only", metavar="STEP", help="只执行一个步骤，需已有前置结果")
    parser.add_argument("--from-step", metavar="STEP", help="从指定步骤开始，需已有前置结果")
    args = parser.parse_args(argv)
    if args.stage == "all" and (args.only or args.from_step):
        parser.error("指定步骤时需要选择一个阶段")
    if args.only and args.from_step:
        parser.error("--only 和 --from-step 不能同时使用")
    if args.compare and args.stage not in ("single_building", "all"):
        parser.error("--compare 需要包含 single_building 阶段")

    env = dict(os.environ, LOWALT3D_RESULTS=str(RESULTS), HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "4")
    for stage in STEPS if args.stage == "all" else [args.stage]:
        steps = STEPS[stage]
        if args.compare and stage == "single_building":
            steps += ("viewer",)
        selected = args.only or args.from_step
        if selected is not None:
            if selected not in steps:
                parser.error(f"{stage} 可用步骤为 {', '.join(steps)}")
            steps = (selected,) if args.only else steps[steps.index(selected) :]
        print(f"{stage} → {STAGES[stage]}", flush=True)
        if args.plan:
            print("  " + " → ".join(steps))
            continue

        work = workdir(STAGES[stage])
        for number, step in enumerate(steps, 1):
            module = f"reconstruction.{stage}.{step}"
            print(f"[{number}/{len(steps)}] {module}", flush=True)
            log, err = work / f"{step}.log", work / f"{step}.err"
            with log.open("wb") as stdout, err.open("wb") as stderr:
                run = subprocess.run(
                    [sys.executable, "-B", "-u", "-m", module],
                    cwd=ROOT,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                )
            if run.returncode:
                print(f"{module} 失败，详见 {err} 和 {log}", file=sys.stderr)
                return run.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
