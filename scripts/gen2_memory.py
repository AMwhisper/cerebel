"""教一次，留得住 · 首批三关的运行入口（设计、种子、门槛见 docs/gen2/skill_memory.md；写死的数在 evaluation/memory_design.py）。

    python scripts/gen2_memory.py gate1            # 第一关：合成检查，不开仿真 → gate1/
    python scripts/gen2_memory.py run script       # 第二关：甲、乙明说脚本各 200 回合；第一关没过就拒绝
    python scripts/gen2_memory.py verify script    # 齐全 → 评分、门槛 → script/report.json；不到 170 就停
    python scripts/gen2_memory.py teach            # 填表教两套记忆，存盘，念一遍 → systems/（另有两套只对调卡片的）
    python scripts/gen2_memory.py run old          # 旧任务链 C2 的 48 号，用脚本重录
    python scripts/gen2_memory.py expect           # 48 号与旧结果核对；独立推算每个回合该停在哪 → expect/expect.json 和校验值
    python scripts/gen2_memory.py run memory       # 第三关 601 回合；没有推算文件就拒绝
    python scripts/gen2_memory.py verify memory    # 逐位比较、停点和理由 → memory/report.json

输出在 runs/gen2_memory/，不覆盖已有的；跑批的办法见 evaluation/batch.py。第四、五关没有写。
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import memory_design as md
from cerebel.evaluation import memory_expect as me
from cerebel.evaluation import memory_stats as ms
from cerebel.evaluation.batch import load_json

BASE = Path("runs/gen2_memory")
EXECUTOR = ("cerebel.runtime.skills", "cerebel.runtime.cards", "cerebel.upper.phrases")
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])


def file_sha(p):
    from cerebel.provenance import sha256_file
    return sha256_file(p)


def needs(path, key, what):
    p = BASE / path
    if not p.exists() or not load_json(p)[key]:
        raise SystemExit(f"{what}还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit(f"{what}之后改过代码：先重做")
    return load_json(p)


def gate1():
    from cerebel.evaluation import memory_synth
    batch.need_clean()
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        res = memory_synth.items(d)
    ok = all(x for *_, x, _ in res)
    lines = ["# 第一关：合成检查", "", *item_table([(f"{n}　{name}", x, text) for n, name, x, text in res])]
    batch.write_new({BASE / "gate1/gate1.json": dump({"passed": ok, "commit": batch.head(), "items": [[str(n), a, bool(x), t] for n, a, x, t in res]}), BASE / "gate1/gate1.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


# ======================================================================
# 教
# ======================================================================
def teach():
    """填表教两套，存盘。只在这个进程里写；第三关的进程只从磁盘读。"""
    from cerebel.runtime.cards import MUST, CardStore, from_form
    from cerebel.upper.phrases import PhraseBook
    root = BASE / "systems"
    if root.exists():
        raise SystemExit(f"{root} 已存在，不覆盖")
    said = {}
    for s in md.ORDER:
        book = PhraseBook(root / s / "upper.json")
        book.teach(md.PHRASE, md.SKILL)
        book.save()
        store = CardStore(root / s / "cards")
        store.save(from_form(md.SKILL, [(t, md.SAY[t]) for t in md.ORDER[s]], order=MUST, if_done="skip"))
        said[s] = store.say(md.SKILL)
        print(f"{md.NAMES[s]}\n{said[s]}\n")
    for s, (up, card) in md.SYSTEMS.items():                        # 只对调卡片：口令文件是自己的，卡片是对方的
        if up != card:
            (root / s / "cards").mkdir(parents=True)
            shutil.copyfile(root / up / "upper.json", root / s / "upper.json")
            shutil.copyfile(root / card / "cards" / f"{md.SKILL}.json", root / s / "cards" / f"{md.SKILL}.json")
    sums = {s: {"upper": file_sha(root / s / "upper.json"), md.SKILL: file_sha(root / s / "cards" / f"{md.SKILL}.json")} for s in md.SYSTEMS}
    batch.write_new({root / "teach.json": dump({"pid": os.getpid(), "time": time.strftime("%F %T"), "commit": batch.head(), "sha256": sums, "said": said})})
    print(f"教完存盘，进程 {os.getpid()} 退出")
    return len({x["upper"] for x in sums.values()}) == 1


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    if name == "script":
        needs("gate1/gate1.json", "passed", "第一关")
        plan = {}
    elif name == "old":
        needs("script/report.json", "gate_passed", "第二关")
        plan = {}
    else:
        needs("script/report.json", "gate_passed", "第二关")
        p = BASE / "expect/expect.json"
        if not p.exists():
            raise SystemExit("没有推算好的停点（expect/expect.json），第三关不能跑")
        sha = (BASE / "expect/expect.sha256").read_text().split()[0]
        if file_sha(p) != sha:
            raise SystemExit("推算文件与存下的校验值不同")
        plan = {"expect_sha256": sha, "systems": load_json(BASE / "systems/teach.json")["sha256"]}
    return batch.launch(__file__, BASE / name, name, {"design_sha256": md.DESIGN_SHA256, "tasks": md.tasks(name), **plan}, n_jobs)


def worker(name, i, n):
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import memory_run as mr
    from cerebel.policies.loading import weights_digest
    out = BASE / name
    mine = sorted(load_json(out / "plan.json")["tasks"], key=lambda t: t["scene"] == md.OLD_SCENE)[i::n]
    todo = [t for t in mine if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != t for k, t in ((md.SCENE, md.BOWL), (md.OLD_SCENE, md.STOVE))):
        raise SystemExit("指令与编号对不上")
    if name == "memory" and load_json(BASE / "systems/teach.json")["pid"] == os.getpid():
        raise SystemExit("教和用应当是两个进程")
    scene, key = None, None
    for t in todo:
        if key != t["scene"]:
            if scene is not None:
                scene.close()
            key = t["scene"]
            scene = LiberoGoalScene(specs[key]["task_id"], substeps=True)
            if len(scene.init_states) != md.STARTS:
                raise SystemExit(f"官方起点有 {len(scene.init_states)} 个")
        t0, log, init = time.time(), mr.MemoryLog(scene, kit.goals), scene.init_states[t["start"]]
        if t["system"] is None:
            r = mr.run_script(scene, kit, t["against"], t["seed"], init, log)
        else:
            root = BASE / "systems" / t["system"]
            r = mr.run_memory(scene, kit, root / "upper.json", root / "cards", t["say"], t["seed"], init, log)
        after = weights_digest(kit.policy.state_dict())
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k != "seed"}, ema_after=after, scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(),
                    seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)      # 齐全之前不看成败
    scene.close()
    if name != "memory" and any(m in sys.modules for m in EXECUTOR):
        raise SystemExit("脚本那一路载入了执行器")
    if file_sha(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def complete(name):
    """齐全、版本、种子、模型校验值、每个记录自洽 → (记录 {文件: rec}, 问题)。不输出成败。"""
    out, plan, recs, bad = BASE / name, load_json(BASE / name / "plan.json"), {}, []
    bad += [] if plan["tasks"] == json.loads(json.dumps(md.tasks(name))) else ["plan.json 的清单与设计不同"]
    for t in plan["tasks"]:
        if not (out / t["file"]).exists():
            bad.append(f"{t['file']} 没有")
            continue
        rec = hs.load(out / t["file"])
        m = rec["meta"]
        want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name}
        bad += [f"{t['file']}：{k} = {m[k]}，应为 {v}" for k, v in want.items() if m[k] != v]
        bad += [f"{t['file']}：{x}" for x in ms.self_check(rec)]
        recs[t["file"]] = rec
    return recs, bad


def same_start(a, b):
    """同一编号的两个记录：起点（s₀）、设施、夹爪初态、场景相同。"""
    return hs.same(a["flat"][:1], b["flat"][:1]) and all(a[k].tolist() == b[k].tolist() for k in hs.WHOLE_KEYS) and a["meta"]["scene_name"] == b["meta"]["scene_name"]


def cost(recs, name):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum((BASE / name / f).stat().st_size for f in recs)
    return f"{len(recs)} 回合、{sum(r['meta']['steps'] for r in recs.values()):,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB"


def verify_script():
    recs, bad = complete("script")
    if not bad:
        pair = [(recs[f"steps/A_ep{e:03d}.npz"], recs[f"steps/B_ep{e:03d}.npz"]) for e in range(md.N)]
        off = [e for e, (a, b) in enumerate(pair) if not same_start(a, b)]
        bad += [f"编号 {e}：甲乙的起点或设施不同" for e in off]
    items = [("齐全与自洽", not bad, f"{len(recs)} 个记录，问题 {len(bad)}"), ("同一编号甲乙的起点、设施、种子相同", not bad, f"{md.N} 对")]
    if bad:
        print("\n".join(item_table(items)), *bad[:20], sep="\n")
        return False
    rows = [ms.row_of(r) for r in recs.values()]
    exp = {(r["meta"]["against"], r["meta"]["episode"]): me.from_record(r, md.ORDER[r["meta"]["against"]]) for r in recs.values()}
    g = ms.gate(rows)
    ok = all(x["passed"] for x in g.values())
    why = hs.table(["照规矩推算的停因", *ms.WHY.values()], [[md.NAMES[o], *(sum(e["why"] == w for (a, _), e in exp.items() if a == o) for w in ms.WHY)] for o in md.ORDER])
    lines = ["# 第二关：两种顺序，明说都做得成", "", *item_table(items), *ms.score_table(rows), *ms.main_lines(rows), "", f"门槛（各自 ≥ {md.GATE}/200）：" + "，".join(f"{md.NAMES[o]} {x['right']} {'过' if x['passed'] else '**没过**'}" for o, x in g.items()), "",
             *why, "没做对的：", "", *ms.wrong_table(rows, exp), "开销：" + cost(recs, "script")]
    batch.write_new({BASE / "script/report.json": dump({"commit": load_json(BASE / "script/plan.json")["commit"], "checks": [[a, bool(b), c] for a, b, c in items], "gate": g, "gate_passed": ok, "main": ms.both_orders(rows), "rows": rows,
                                                     "predictions": ms.predictions(rows)}), BASE / "script/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


def check_old(rec, stage, episode=md.OLD["episode"]):
    """48 号重录的脚本回合与旧 results.json 比：事件、命令、上层记录、移位逐项相同；末端、旋钮、夹爪、物体按旧文件的 4 位小数比 → (比过的项数, 不同的)。"""
    old = load_json(md.OLD["file"])["episodes"][episode]
    m, T = rec["meta"], rec["meta"]["steps"]
    pair = {k: (m[k], old[k]) for k in ("seed", "steps", "finish", "events", "commands", "trace", "start_checks")}
    pair["起点"] = (m["start_desc"], old["start"])
    pair["结束时的谓词"] = (m["end_pred"], [old["end"]["predicates"][t] for t in (md.BOWL, md.STOVE)])
    r4 = lambda a: np.round(a, 4)
    eef = np.c_[np.arange(1, T + 1), stage, rec["actor"], r4(rec["state_eef_pos"][1:]), r4(rec["state_eef_quat"][1:])]
    pair["末端轨迹"] = (eef.tolist(), [[x[0], x[1], int(x[2] == "r"), *x[3:]] for x in old["traj"]])
    world = np.c_[np.arange(1, T + 1), r4(rec["state_fixture_qpos"][1:]), r4(rec["state_gripper_qpos"][1:]), r4(rec["state_obj_pos"][1:]).reshape(T, -1), r4(rec["state_obj_quat"][1:]).reshape(T, -1)]
    pair["设施、夹爪、物体"] = (world.tolist(), old["world"])
    return len(pair), [k for k, (a, b) in pair.items() if a != b]


def expect():
    """先核 48 号，再推算，存成文件和校验值。只读第二关和 48 号的脚本记录。"""
    needs("script/report.json", "gate_passed", "第二关")
    recs, bad = complete("script")
    olds, bad2 = complete("old")
    if bad or bad2:
        print(*bad, *bad2, sep="\n")
        return False
    rec = next(iter(olds.values()))
    # 旧记录的"阶段"是上层处理完这一步之后的：报完成的那一步已经算下一件，最后一步仍算第二件
    first = md.ORDER["B"][0]
    r1 = next(s for s, t in rec["meta"]["done"] if t == first)
    n, off = check_old(rec, (np.arange(1, rec["meta"]["steps"] + 1) >= r1).astype(int))
    e48 = me.plain(me.from_record(rec, md.ORDER["B"]))
    ev = [(x["kind"], x["step"]) for x in rec["meta"]["events"]]
    want = [("done", md.OLD["done1"]), ("reposition", md.OLD["reposition"]), ("done", md.OLD["end"])]
    ok = not off and ev == want and (e48["stop"], e48["why"], e48["which"]) == (md.OLD["stop"], "lost", [md.STOVE])
    print(f"48 号重录与旧结果：{n} 项，不同 {off or 0}；事件 {ev}；推算第 {e48['stop']} 步停，{e48['why']} {e48['which']}（按旧记录推算是第 {md.OLD['stop']} 步）")
    if not ok:
        print("对不上：停下查，不改规则去凑。没有写推算文件")
        return False
    one = {(r["meta"]["against"], r["meta"]["episode"]): me.from_record(r, md.ORDER[r["meta"]["against"]]) for r in recs.values()}
    table = {}
    for t in md.tasks("memory"):
        e = e48 if t["group"] == "lost" else (me.with_first_done if t["group"] == "pre" else me.plain)(one[t["against"], t["episode"]])
        table[t["file"]] = e
    p = BASE / "expect/expect.json"
    batch.write_new({p: dump({"commit": batch.head(), "script_commit": load_json(BASE / "script/plan.json")["commit"], "old": {"items": n, "different": off, "events": ev}, "expect": table})})
    sha = file_sha(p)
    batch.write_new({BASE / "expect/expect.sha256": f"{sha}  expect.json\n"})
    print(f"推算了 {len(table)} 个回合，存好；SHA-256 {sha}")
    return True


GROUPS = {("mem", "A"): "甲照记忆做", ("mem", "B"): "乙照记忆做", ("swap", "AB"): "甲的口令 + 乙的卡片", ("swap", "BA"): "乙的口令 + 甲的卡片", ("pre", "A"): "先开好炉子，再对甲说口令", ("pre", "B"): "先放好碗，再对乙说口令",
          ("lost", "B"): "旧 C2 的 48 号，对乙说口令"}


def verify_memory():
    plan, teach_ = load_json(BASE / "memory/plan.json"), load_json(BASE / "systems/teach.json")
    recs, bad = complete("memory")
    exp = load_json(BASE / "expect/expect.json")["expect"]
    sha = file_sha(BASE / "expect/expect.json")
    bad += [] if sha == plan["expect_sha256"] == (BASE / "expect/expect.sha256").read_text().split()[0] else ["推算文件的校验值变了"]
    scripts = {(t["against"], t["episode"], t["scene"]): BASE / name / t["file"] for name in ("script", "old") for t in md.tasks(name)}
    ups = {x["upper"] for x in plan["systems"].values()}
    bad += [] if len(ups) == 1 and plan["systems"] == teach_["sha256"] else ["四套记忆的口令文件应当一样，并且就是教的那一份"]
    diff, steps, inputs = {}, {}, {}
    for f, rec in recs.items():
        m = rec["meta"]
        k = (m["group"], m["system"])
        other = hs.load(scripts[m["against"], m["episode"], m["scene"]])
        inp = [] if same_start(rec, other) and all(m[x] == other["meta"][x] for x in ("seed", "start", "scene", "ckpt_sha256", "ema")) else ["起点、种子、场景或模型"]
        inp += [] if m["memory"] == plan["systems"][m["system"]] and m["memory_same"] else ["口令文件或卡片的校验值"]
        inp += [] if m["pid"] != teach_["pid"] else ["教和用是同一个进程"]
        if inp:
            inputs[f] = inp
        n, d = ms.compare(rec, other, exp[f])
        steps[k] = steps.get(k, 0) + n
        if d:
            diff[f] = d
    items = [("齐全与自洽，模型校验值前后相同", not bad, f"{len(recs)} 个记录，问题 {len(bad)}"), ("口令、卡片以外的输入相同；口令文件四套一样；教和用不是同一个进程", not inputs, f"不同 {len(inputs)}")]
    if bad or inputs:
        print("\n".join(item_table(items)), *bad[:20], *list(inputs.items())[:20], sep="\n")
        return False
    count = lambda k, f: sum(f(x, exp[y]) for y, x in recs.items() if (x["meta"]["group"], x["meta"]["system"]) == k)
    prog = hs.table(["检查", "回合", "比过的步", "与哪份脚本比", "不符的回合"], [[v, count(k, lambda r, e: True), f"{steps[k]:,}", md.NAMES[md.SYSTEMS[k[1]][1] if k[0] != "pre" else md.OTHER[k[1]]] + ("（48 号重录）" if k[0] == "lost" else ""),
                                                                                sum(1 for f in diff if (recs[f]["meta"]["group"], recs[f]["meta"]["system"]) == k)] for k, v in GROUPS.items()])
    mid = lambda e, w: e["said"] and e["why"] == w
    stop = hs.table(["检查", "回合", "没轮到说口令（第一件超时）", "报完成", "做完但某件不成立", "丢了停下", "超时停下"],
                    [[v, count(k, lambda r, e: True), count(k, lambda r, e: not e["said"]), *(count(k, lambda r, e, w=w: mid(e, w)) for w in ("done", "not_true", "lost", "timeout"))] for k, v in GROUPS.items()])
    rows = [dict(ms.row_of(r), file=f) for f, r in recs.items()]
    mem = [r for r in rows if r["group"] == "mem"]
    script_rows = load_json(BASE / "script/report.json")["rows"]
    stops = [dict(exp[r["file"]], file=r["file"]) for r in mem if exp[r["file"]]["said"]]
    pred = ms.predictions(script_rows, mem, len(diff), stops)
    skip = [["先开好炉子，再对甲说口令", "A"], ["先放好碗，再对乙说口令", "B"]]
    skips = hs.table(["", "分母", "测到了跳过（跳过已做好的，只做另一件，报完成）", "先做的那件没做好", "中途交还"],
                     [[a, md.SHORT, count(("pre", s), lambda r, e: r["meta"]["report"] is not None and r["meta"]["report"]["kind"] == "done" and len(r["meta"]["report"]["info"]["skipped"]) == 1),
                       count(("pre", s), lambda r, e: r["meta"]["report"] is None), count(("pre", s), lambda r, e: r["meta"]["report"] is not None and r["meta"]["report"]["kind"] != "done")] for a, s in skip])
    lost = next(r for r in recs.values() if r["meta"]["group"] == "lost")["meta"]
    lost_line = f"48 号：第 {lost['steps']} 步停下，报“{'、'.join(md.SAY[t] for t in lost['report']['info']['which'])}”丢了（{lost['report']['info']['why']}），下达过 {len(lost['atoms'])} 条原子指令，放碗的策略一步没走：{bool((np.asarray(next(r for r in recs.values() if r['meta']['group'] == 'lost')['actor'])[lost['atoms'][1][0]:] == 1).all())}。"
    halted = [[f"{md.NAMES[r['against']]}", r["episode"], f"第 {exp[r['file']]['stop']} 步", ms.WHY[exp[r["file"]]["why"]], "、".join(md.SAY[t] for t in exp[r["file"]]["which"])] for r in mem if exp[r["file"]]["why"] != "done"]
    lines = ["# 第三关：照记忆做", "", *item_table(items), "## 程序有没有按卡片走", "", f"**不符 {len(diff)} 处。**比的是：状态、命令、控制器目标、接触、两个谓词、下给中间层的原子指令，以及停点、理由、跳过。", "", *prog, *stop, *skips, lost_line, "",
             "## 动作有没有做对", "", "照记忆做的甲、乙各 200：", "", *ms.score_table(mem), *ms.main_lines(mem), "", "没有报完成的：", "", *hs.table(["", "编号", "停在", "为什么", "哪件"], halted),
             "## 预测", "", *hs.table(["", "内容", "数", "判定"], pred), "开销：" + cost(recs, "memory")]
    batch.write_new({BASE / "memory/report.json": dump({"commit": plan["commit"], "passed": not diff, "checks": [[a, bool(b), c] for a, b, c in items], "different": diff, "main": ms.both_orders(mem), "predictions": pred, "rows": rows}),
                     BASE / "memory/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    for f, d in list(diff.items())[:20]:
        print(f, d)
    return not diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("gate1", "teach", "expect"):
        sub.add_parser(c)
    names = ("script", "old", "memory")
    p = sub.add_parser("run")
    p.add_argument("batch", choices=names)
    p.add_argument("--jobs", type=int, default=8)
    p = sub.add_parser("worker")
    p.add_argument("batch", choices=names)
    p.add_argument("i", type=int)
    p.add_argument("n", type=int)
    sub.add_parser("verify").add_argument("batch", choices=("script", "memory"))
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    ok = {"gate1": gate1, "teach": teach, "expect": expect}[a.cmd]() if a.cmd in ("gate1", "teach", "expect") else run(a.batch, a.jobs) if a.cmd == "run" else {"script": verify_script, "memory": verify_memory}[a.batch]()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
