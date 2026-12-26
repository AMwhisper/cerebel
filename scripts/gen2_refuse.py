"""听不懂、不能做的话，不动手上的活 · 核对的运行入口（设计见 docs/gen2/pause.md 第 12 节）。只核一致，不算成功率。

    python scripts/gen2_refuse.py synth            # 合成检查，不开仿真 → synth/
    python scripts/gen2_refuse.py run memory       # 「教一次」第三关抽过的 25 回合重跑；合成检查没过就拒绝 → memory/
    python scripts/gen2_refuse.py verify memory    # 与 A 第三关的旧记录逐位比 → memory/report.json
流程那 105 回合用 scripts/gen2_adopt.py 的四条命令，都加 --out runs/gen2_refuse/flow。

输出在 runs/gen2_refuse/，不覆盖已有的；跑批的办法见 evaluation/batch.py。清单和比法同 gen2_pickwait.py 的 memory 那一批，另写在这里：那个入口之后改过代码就拒绝运行，也不改它。
"""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE, OLD = Path("runs/gen2_refuse"), Path("runs/gen2_memory")
SKIP = {"git_commit", "git_dirty", "batch", "seconds", "pid"}       # 不比的：提交号、批次名、耗时、进程号
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def synth():
    from cerebel.evaluation import refuse_synth
    batch.need_clean()
    with tempfile.TemporaryDirectory() as d:
        items = refuse_synth.items(d)
    ok, lines = all(x for _, x, _ in items), ["# 合成检查：听不懂、不能做的话，不动手上的活", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


def tasks():
    return pd.tasks("memory")


def run(n_jobs):
    needs()
    return batch.launch(__file__, BASE / "memory", "memory", {"tasks": tasks(), "systems": load_json(OLD / "systems/teach.json")["sha256"]}, n_jobs)


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import memory_run as mr
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    mine = sorted(load_json(out / "plan.json")["tasks"], key=lambda t: t["scene"])[i::n]
    todo = [t for t in mine if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != TEXT[k] for k in SOURCES):
        raise SystemExit("指令与编号对不上")
    scene, key = None, None
    for t in todo:
        if key != t["scene"]:
            if scene is not None:
                scene.close()
            key = t["scene"]
            scene = LiberoGoalScene(specs[key]["task_id"], substeps=True)
        t0, root = time.time(), OLD / "systems" / t["system"]
        log = mr.MemoryLog(scene, kit.goals)
        r = mr.run_memory(scene, kit, root / "upper.json", root / "cards", t["say"], t["seed"], scene.init_states[t["start"]], log)
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


def compare(rec, old):
    """→ (比过的步数, 比过的列数, 比过的记录信息项数, 不同的项)。两边的列要一样；接触按刚体名比。"""
    T, m, o = len(rec["action_cmd"]), rec["meta"], old["meta"]
    keys, info = [k for k in old if k != "meta" and not k.startswith("contact_")], [k for k in o if k not in SKIP]
    d = [k for k in keys if k not in rec or not hs.same(rec[k], old[k])] + ([] if set(rec) == set(old) and hs.contacts(rec, T) == hs.contacts(old, T) else ["接触，或者两边的列不同"])
    return T, len(keys) + 1, len(info), d + [f"meta.{k}" for k in info if m.get(k) != o[k]] + ([] if set(m) == set(o) else ["记录信息的项不同"])


def verify():
    from cerebel.evaluation import memory_stats as ms
    batch.need_clean()
    plan, bad, diff, steps, kinds, size = load_json(BASE / "memory/plan.json"), [], [], 0, Counter(), []
    if plan["tasks"] != json.loads(json.dumps(tasks())):
        raise SystemExit("plan.json 的清单与设计不同")
    taught = load_json(OLD / "systems/teach.json")
    for t in plan["tasks"]:
        p = BASE / "memory" / t["file"]
        if not p.exists():
            bad.append(f"{t['file']} 没有")
            continue
        rec = hs.load(p)
        m = rec["meta"]
        want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": "memory"}
        bad += [f"{t['file']}：{k} = {m.get(k)}，应为 {v}" for k, v in want.items() if m.get(k) != v] + [f"{t['file']}：{x}" for x in ms.self_check(rec)]
        bad += [] if m["memory"] == taught["sha256"][m["system"]] and m["memory_same"] and m["pid"] != taught["pid"] else [f"{t['file']}：口令文件或卡片的校验值"]
        n, cols, keys, d = compare(rec, hs.load(OLD / "memory" / t["file"]))
        steps, size = steps + n, [*size, (cols, keys)]
        diff += [f"{t['file']}：{d}"] if d else []
        kinds[m["report"]["info"]["why"] if m["report"] else "没轮到说口令"] += 1
    items = [("齐全与自洽，模型和记忆文件的校验值不变", not bad and len(size) == len(plan["tasks"]), f"{len(size)} 个记录，问题 {len(bad)}"), ("与 A 第三关的旧记录从头到尾逐位相同", not diff, f"{len(size)} 回合、{steps:,} 步，每回合比 {min(size)[0]} 列、{min(x[1] for x in size)} 项记录信息，不同 {len(diff)}；停因 {dict(kinds)}")]
    if not all(ok for _, ok, _ in items):
        print("\n".join(item_table(items)), *(bad + diff)[:30], "有一条没过：停。没有写报表", sep="\n")
        return False
    q = [json.loads(x) for x in open(BASE / "memory/queue.jsonl")]
    lines = ["# 「教一次」抽过的 25 回合：与旧记录逐位比", "", *item_table(items), f"开销：{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒"]
    batch.write_new({BASE / "memory/report.json": dump({"passed": True, "commit": plan["commit"], "report_commit": batch.head(), "items": plain(items)}), BASE / "memory/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    for c in ("run", "verify", "worker"):
        p = sub.add_parser(c)
        p.add_argument("batch", choices=("memory",))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        if c == "run":
            p.add_argument("--jobs", type=int, default=13)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (synth() if a.cmd == "synth" else run(a.jobs) if a.cmd == "run" else verify()) else 1)


if __name__ == "__main__":
    main()
