"""放完先抬手，再移位 · 运行入口（设计、种子、判据见 docs/gen2/retreat.md；写死的数在 evaluation/retreat_design.py）。

    python scripts/gen2_retreat.py synth           # 第 6 节第 1 条：合成检查，不开仿真 → synth/
    python scripts/gen2_retreat.py run old         # 第 6 节第 2 条：C 的旧种子 30 回合，只跑原样；合成检查没过就拒绝
    python scripts/gen2_retreat.py verify old      # 从头到尾与 C 的旧记录逐位比 → old/report.json
    python scripts/gen2_retreat.py run main        # 正式批 1,800 回合；上面两样没过就拒绝
    python scripts/gen2_retreat.py verify main     # 先核齐全、前缀、命令、噪声，有一条不过就停、不看成败；都过了才算分、出表 → main/report.json

输出在 runs/gen2_retreat/，不覆盖已有的；跑批的办法见 evaluation/batch.py：同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from cerebel.config import REGIONS_PATH, ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import jam_stats as js
from cerebel.evaluation import pickwait_stats as ps
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation import retreat_report as rp
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.pickwait_design import STOVE, STOVE_GOAL
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE, OLD = Path("runs/gen2_retreat"), Path("runs/gen2_pickwait/wait")
NEEDS = {"old": ("synth/report.json",), "main": ("synth/report.json", "old/report.json")}
WHAT = {"synth/report.json": "合成检查", "old/report.json": "与 C 旧记录的核对"}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def region():
    return load_json(REGIONS_PATH)["instructions"][STOVE]


def needs(name):
    for path in NEEDS[name]:
        p = BASE / path
        if not p.exists() or not load_json(p)["passed"]:
            raise SystemExit(f"{WHAT[path]}还没有过，不能往下跑")
        if not batch.same_code(load_json(p)["commit"]):
            raise SystemExit(f"{WHAT[path]}之后改过代码：先重做")


def write(name, commit, items, lines, **more):
    batch.write_new({BASE / name / "report.json": dump({"commit": commit, "report_commit": batch.head(), "items": plain(items), **more}), BASE / name / "report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))


def synth():
    from cerebel.evaluation import retreat_synth
    batch.need_clean()
    items = retreat_synth.items()
    ok = all(x for _, x, _ in items)
    write("synth", batch.head(), items, ["# 第 6 节第 1 条：合成检查", "", *item_table(items)], passed=ok)
    return ok


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    needs(name)
    return batch.launch(__file__, BASE / name, name, {"design_sha256": rd.DESIGN_SHA256, "tasks": rd.tasks(name)}, n_jobs)


def worker(name, i, n):
    needs(name)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import retreat as rr
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = [t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != TEXT[k] for k in SOURCES) or (specs[8]["text"], specs[8]["goal"]) != (STOVE, STOVE_GOAL):
        raise SystemExit("指令与编号对不上")
    scene = LiberoGoalScene(specs[todo[0]["scene"]]["task_id"], substeps=True)
    if len(scene.init_states) != rd.STARTS or len({t["scene"] for t in todo}) != 1:
        raise SystemExit(f"官方起点有 {len(scene.init_states)} 个，或者不止一个场景")
    for t in todo:
        t0 = time.time()
        log = rr.RetreatLog(scene, STOVE_GOAL)
        r = rr.run_retreat(scene, kit, t, scene.init_states[t["start"]], log)
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)      # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def records(name, plan, tasks, reg):
    """读这些回合并逐个核：在不在、来源信息、模型校验值前后、自己前后对不对得上。→ ({文件: 记录}, 问题)。"""
    out, recs, bad = BASE / name, {}, []
    for t in tasks:
        if not (out / t["file"]).exists():
            bad.append(f"{t['file']} 没有")
            continue
        rec = hs.load(out / t["file"])
        want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name}
        bad += [f"{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]
        bad += [f"{t['file']}：{x}" for x in rt.self_check(rec, reg)]
        recs[t["file"]] = rec
    return recs, bad


def plan_of(name):
    plan = load_json(BASE / name / "plan.json")
    return plan, [] if plan["tasks"] == json.loads(json.dumps(rd.tasks(name))) else ["plan.json 的清单与设计不同"]


def cost(name, n, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return f"开销：{n} 回合、{steps:,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB"


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def verify_old(n_jobs=1):
    batch.need_clean()
    plan, bad = plan_of("old")
    recs, x = records("old", plan, plan["tasks"], region())
    bad += x
    items = [("齐全与自洽：触发、窗口、停点、移位、计数、采样、停住和移位的命令从逐步记录重算相同", not bad, f"{len(recs)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    diff, steps = [], 0
    for f, rec in recs.items():
        n, d = ps.whole_diff(rec, hs.load(OLD / rd.old_file(rec["meta"])))      # 只比原有的列；新加的 away 和手臂记录不在里面
        steps += n
        diff += [f"{f}：{d}"] if d or rec["away"].any() or rec["meta"]["inserts"] else []
    items.append(("2. 新入口跑“原样”，从头到尾与 C 的旧记录逐位相同（这批也开着手臂记录）", not diff, f"{len(recs)} 回合、{steps:,} 步，不同 {len(diff)}"))
    if diff:
        return refuse(items, diff)
    write("old", plan["commit"], items, ["# 第 6 节第 2 条：与 C 的旧记录逐位相同", "", *item_table(items), cost("old", len(recs), steps)], passed=True)
    return True


def arms_of(plan, e):
    return [t for t in plan["tasks"] if t["episode"] == e]


def check(plan, reg, e):
    """第 e 号的几个记录：齐全、自洽、前缀、插和移位的命令、噪声。不看成败。"""
    recs, bad = records("main", plan, arms_of(plan, e), reg)
    if bad:
        return {"bad": bad, "n": len(recs)}
    R, n, wrong = {(r["meta"]["way"], r["meta"]["target"]): r for r in recs.values()}, Counter(), []
    top = {}
    for (w, k), r in R.items():
        x = rt.replay(r, reg)
        hold, ins, gap = rt.hold_gap(r, x)
        mv, gap2 = rt.move_gap(r, x)
        n.update(hold=hold, insert=ins, inserted=int(ins > 0), move=mv, moved=int(mv > 0))
        top["hold"], top["move"] = max(top.get("hold", 0), gap), max(top.get("move", 0), gap2)
        quiet = (r["away"] > 0) | (r["phase"] >= 0) | (r["hold"] != 0)
        wrong += [f"{e} 号 {w} {k}：停住、插或移位时采了样"] if r["sampled"][quiet].any() else []
        if w == "as_is":
            continue
        m, whole, d = rt.against(r, R["as_is", k], reg)
        n.update(pre=1, pre_steps=m, whole=int(whole))
        wrong += [f"{e} 号 {w} {k} 对原样，到第 {m} 步：{d}"] if d else []
        if x["s"] is not None:
            a, b = rt.late_noise(R["as_is", k], x["s"]), rt.late_noise(r, x["s"])
            m = min(len(a), len(b))
            n.update(noise=m, noise_pairs=int(m > 0))
            wrong += [f"{e} 号 {w} {k}：开炉子那一段的随机流对不上"] if a[:m] != b[:m] else []
    return {"bad": [], "n": len(recs), "total": sum(r["meta"]["steps"] for r in recs.values()), "count": dict(n), "top": top, "wrong": wrong}


def score(plan, reg, q_star, e):
    return [rt.row_of(hs.load(BASE / "main" / t["file"]), reg, q_star) for t in arms_of(plan, e)]


_clear = None


def clear_start():
    global _clear
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs
    from cerebel.evaluation.retreat import Clearance
    scene = LiberoGoalScene(instruction_specs()[1]["task_id"])
    scene.reset(seed=0)
    _clear = Clearance(scene.physics)


def clear_one(a):
    """(文件, [步]) → 每一步那时左右指的最低处比碗沿高多少。"""
    path, steps = a
    flat = hs.load(path)["flat"]
    return [None if t is None else _clear(flat[t]) for t in steps]


def clearance(rows, n_jobs):
    """开始平移之前、平移以后第一次碰着碗时的余量。只用来解释，不进任何判定。"""
    todo = [r for r in rows if r["level_at"] is not None or r["hit_at"] is not None]
    with Pool(n_jobs, clear_start) as pool:
        got = pool.map(clear_one, [(BASE / "main" / f"steps/{r['way']}_{r['target']}_ep{r['episode']:03d}.npz", (r["level_at"], r["hit_at"])) for r in todo], chunksize=8)
    for r, (a, b) in zip(todo, got):
        r.update(clear_level=a, clear_hit=b)


def verify_main(n_jobs=14):
    batch.need_clean()                                              # 报表代码也要是提交过的
    plan, bad = plan_of("main")
    reg, todo = region(), sorted({t["episode"] for t in plan["tasks"]})
    pool = None if n_jobs == 1 else Pool(n_jobs)
    each = lambda f: list(map(f, todo)) if pool is None else pool.map(f, todo, chunksize=4)
    got = each(partial(check, plan, reg))
    bad += [x for g in got for x in g["bad"]]
    items = [("6. 齐全，同一个提交；4. 与自己前后对得上：触发、窗口、停点、插的步、净升高、移位每一步的相、计数、采样、报过的事", not bad, f"{sum(g['n'] for g in got):,} 个记录，提交 {plan['commit'][:7]}，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    wrong, n = [x for g in got for x in g["wrong"]], Counter()
    for g in got:
        n.update(g["count"])
    top = {k: max(g["top"][k] for g in got) for k in ("hold", "move")}
    has = lambda *w: any(any(y in x for y in w) for x in wrong)
    items += [("3. 同编号、同去向的几支，到停满为止逐位相同；没走到停满或不用移位的整条相同", not has("对原样"), f"{n['pre']:,} 对、{n['pre_steps']:,} 步，其中整条比的 {n['whole']} 对"),
              ("4. 停住和插的命令另写程序从 State 重算相同；移位每一步的命令也相同，起点是插完那一刻的位姿；都没有采样", not has("采了样") and max(top.values()) < rt.TOL, f"停住 {n['hold']:,} 步，其中插的 {n['insert']:,} 步（{n['inserted']} 回合），最大差 {top['hold']:.1e}；移位 {n['move']:,} 步（{n['moved']} 回合），最大差 {top['move']:.1e}"),
              ("5. 开炉子那一段，几支的噪声相同，随机流没有被插的那段动过", not has("随机流"), f"{n['noise_pairs']:,} 对、{n['noise']:,} 块")]
    if not all(ok for _, ok, _ in items):
        return refuse(items, wrong)
    order = {(w, k): i for i, (w, k, _) in enumerate(rd.ARMS)}
    rows = sorted((r for g in each(partial(score, plan, reg, js.elbow()["q_star"])) for r in g), key=lambda r: (order[r["way"], r["target"]], r["episode"]))
    clearance(rows, n_jobs)
    rep = rp.report(rows)
    write("main", plan["commit"], items, ["# 放完先抬手，再移位：1,800 回合", "", *item_table(items), *rp.lines(rep, rows), cost("main", len(rows), sum(g["total"] for g in got))], passed=rep["tests"]["one"]["passed"] and rep["tests"]["two"]["passed"], **rep, rows=rows)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    for c in ("run", "worker", "verify"):
        p = sub.add_parser(c)
        p.add_argument("batch", choices=tuple(NEEDS))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        else:
            p.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    ok = synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else {"old": verify_old, "main": verify_main}[a.batch](a.jobs)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
