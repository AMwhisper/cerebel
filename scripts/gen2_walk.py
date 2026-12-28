"""边走边对（N）的运行入口。设计、判据、登记见 docs/gen2/walk.md，跑批用的数在 evaluation/walk_design.py；核对那边的清单从设计原文里读（walk_stats.registered）。

    python scripts/gen2_walk.py synth         # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → 跑数据以前那次在 synth/，加了补充以后重做的在 synth_b/
    python scripts/gen2_walk.py run off       # 开关关着的 40 局，和 J 的原位·现在整局逐位比；有一个数不同就停
    python scripts/gen2_walk.py run again     # J 的对准重跑 20 局，和旧记录逐位比；有一个数不同就停
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_walk；下面几步都会核）
    python scripts/gen2_walk.py run align     # 补 J 的对准，1,000 回合
    python scripts/gen2_walk.py run walk      # 边走边对，3,600 回合
    python scripts/gen2_walk.py replay        # 控制器目标粗查过了线的几局，照记下来的命令原样回放，不叫策略 → replay/（2026-12-28 的补充，见 walk.md）
    python scripts/gen2_walk.py verify        # 从头核，出四条和全部报表 → main/

输出在 runs/gen2_walk/（--out 换目录），不覆盖已有的，不往 J 的目录里写；对照是 J 的旧记录，只读，用以前、用完以后各照封存清单核一遍。四批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
十个方向都摆不成的编号也存一个文件，只有说明，没有逐步记录。
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import ROOT, Config
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import walk_design as wd
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, STOP, THING
from cerebel.evaluation.batch import load_json

BASE = Path(wd.OUT)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_walk")
AGAIN = Path(__file__).with_name("gen2_walk_recount.py")
AFTER = {"off": (), "again": (), "align": ("off", "again"), "walk": ("off", "again", "align")}      # 哪几批要先跑完
WALK = wt.WALK
dump = lambda x: json.dumps(wt.tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs(name="synth"):
    """name：跑数据看 synth；核对、回放看加了补充以后重做的 synth_b。"""
    p = BASE / name / "report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def digest_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else "没有"


def sealed():
    """J 的旧记录照封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
    want = {line[66:].strip(): line[:64] for line in Path(wd.SEAL).read_text().splitlines()}
    with Pool(8) as pool:
        wrong = sum(a != b for a, b in zip(pool.map(digest_of, want, chunksize=64), want.values()))
    return ["清单自己变了"] * (wd.SEAL_SHA != digest_of(wd.SEAL)) + [f"清单有 {len(want)} 个，应为 {wd.SEALED}"] * (len(want) != wd.SEALED) + [f"变了或者没有的 {wrong} 个"] * bool(wrong), len(want)


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    needs()
    for x in AFTER[name]:
        p = BASE / x / "plan.json"
        if not p.exists() or batch.missing(BASE / x, load_json(p)["tasks"]):
            raise SystemExit(f"{x} 还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit(f"几批要在同一个提交上跑：现在的提交和 {x} 的不同")
    bad, n = sealed()
    print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    if bad:
        raise SystemExit("旧记录变了")
    if AFTER[name]:
        if not all([same_as_old(x) for x in ("off", "again")]):
            raise SystemExit("关着的、重跑的和旧记录不同：不能往下跑")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": wd.DESIGN_SHA256, "tasks": wd.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (bool(AFTER[name]) or same_as_old(name))


def same_as_old(name):
    """关着的、重跑的，和 J 的旧记录整局逐位比 → 全相同没有。每次都重新比，不存结论；只印是哪几项不同。"""
    lines, bad = [x for x in wt.registered() if x["batch"] == name], []
    for x in lines:
        d = wt.whole(hs.load(BASE / x["path"]), hs.load(wt.old_path(x["layout"], x["way"], x["instr"], x["episode"])), name == wt.OFF)
        bad += [f"{x['path']}：{[y for _, y in d][:5]}"] if d else []
    print(f"{ {'off': '开关关着', 'again': 'J 的对准重跑'}[name]}：{len(lines)} 局，和旧记录不同的 {len(bad)} 局 {bad[:3] or ''}", flush=True)
    return not bad and len(lines) > 0


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import align as al
    from cerebel.evaluation import walk as wk
    from cerebel.evaluation.pause import PauseLog
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    go = wk.run if name in (wt.OFF, WALK) else al.run               # 对准照 J 的，一个字不改
    scene, at = None, None
    for t in todo:
        t0, k = time.time(), t["instr"]
        if specs[k]["task_id"] != t["scene"]:
            raise SystemExit("指令与编号、场景对不上")
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"]
        if len(scene.init_states) != ad.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(scene.init_states)} 个起点，应为 {ad.STARTS}")
        sc = wk.place(scene, t, specs[k]["goal"])                   # 用 J 的 Placed，候选方向从这次的表里取
        log = PauseLog(sc)
        who = lambda: dict(info, batch=name, **t, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", fixtures="random", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        try:
            r, full = go(sc, kit, t, specs[k]["text"], [s["goal"] for s in specs], scene.init_states[t["start"]], None, log)
        except al.NoPlace as x:
            batch.save_once(out / t["file"], {"meta": np.array(json.dumps(dict(who(), placed=x.told, nowhere=True), ensure_ascii=False))}, i)
        else:
            batch.save_once(out / t["file"], {**log.arrays(dict(who(), **{a: b for a, b in r.items() if a not in t}, placed=sc.told)), **full}, i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 补充：粗查过了线的，照记录的命令回放
# ======================================================================
AFRESH = "synth_b"
CHECKERS = {"src/cerebel/evaluation/walk_stats.py", "src/cerebel/evaluation/walk_synth.py", "scripts/gen2_walk.py", "scripts/gen2_walk_recount.py"}      # 数据跑完以后只许改这几个核对用的


def far_of(path):
    """→ 过了线的 [(第几步, 第几轴, 差几毫米)]。"""
    rec = hs.load(path)
    return [] if rec["meta"].get("nowhere") else wt.over_line(rec)


def replay_one(path):
    """从开局起，把记下来的命令原样发到过线那一步做完，不叫策略 → 逐步的状态、控制器的目标，每个小拍以前手真的在哪。仿真的内部只经 scene.physics 看，只读。"""
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs
    from cerebel.evaluation import walk as wk
    rec = hs.load(path)
    m, n = rec["meta"], max(s for s, *_ in wt.over_line(rec))
    spec = instruction_specs()[m["instr"]]
    scene = LiberoGoalScene(spec["task_id"], substeps=True)
    sc = wk.place(scene, {k: m[k] for k in ("layout", "way", "instr", "episode")}, spec["goal"])
    state = sc.reset(scene.init_states[m["start"]], seed=m["seed"], fixtures=None)
    sim, arm = sc.physics.sim, sc.physics.arm_controller()
    site, hand, goal, one_step = sim.model.site_name2id(arm.eef_name), [], [], sim.step
    here = lambda: np.array(sim.data.site_xpos[site])

    def watched(*a, **kw):
        hand.append(here())
        return one_step(*a, **kw)
    sim.step, rows = watched, [state]
    for c in rec["action_cmd"][:n]:
        rows.append(sc.step(c))
        goal.append(np.array(arm.goal_pos))
    hand.append(here())
    scene.close()
    return {**{k: np.array([r[k.removeprefix("state_")] for r in rows]) for k in wt.BACK}, "cmd": rec["action_cmd"][:n].copy(), "goal": np.array(goal), "hand": np.array(hand), "meta": np.array(json.dumps({"from": str(path), "sha256": digest_of(path), "steps": n, "data_commit": m["git_commit"], "commit": batch.head()}, ensure_ascii=False))}


def replay():
    """过了线的都回放一遍，另存在 replay/ 下同样的文件名，不覆盖。只印是哪几局，不露成败。"""
    batch.need_clean()
    needs(AFRESH)
    X = [x["path"] for x in wt.registered() if x["batch"] in (WALK, wt.OFF)]
    with Pool(14) as pool:
        far = [p for p, v in zip(X, pool.map(far_of, [BASE / p for p in X], chunksize=16)) if v]
    for p in far:
        batch.save_once(BASE / "replay" / p, replay_one(BASE / p), 0)
    print(f"控制器目标粗查：看了 {len(X):,} 局，过了线的 {len(far)} 局 {far}；回放存在 {BASE / 'replay'}")
    return True


def untouched(commit):
    """跑数据的程序从 commit 到现在动过没有 → 问题。src、scripts 里只许 CHECKERS 变；这个文件里 run、worker 两段一个字不许变。"""
    import ast
    was = batch.git("diff", "--name-only", commit, "HEAD", "--", "src", "scripts").split()
    old, new = (batch.git("show", f"{c}:scripts/gen2_walk.py") for c in (commit, "HEAD"))
    part = lambda s, name: next(ast.get_source_segment(s, f) for f in ast.parse(s).body if isinstance(f, ast.FunctionDef) and f.name == name)
    return [f"{p} 变了" for p in was if p not in CHECKERS] + [f"{f} 变了" for f in ("run", "worker") if part(old, f) != part(new, f)]


# ======================================================================
# 核对
# ======================================================================
def words():
    """另拼五样要的：每条指令的向量、名字的向量。只读模型文件里存的，不建模型、不用显卡。"""
    import torch

    from cerebel.envs.libero import instruction_specs
    from cerebel.evaluation import handoff_design as hd
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    return [np.asarray(vec[s["text"]]) for s in instruction_specs()], {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def feeds_of(say, rec, x):
    import torch
    torch.set_num_threads(1)
    return wt.fed_check(rec, x, torch.from_numpy(say[0][rec["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())


def formula():
    """挪的方向，照 J 登记的公式另算一遍。"""
    return 2 * np.pi * np.random.default_rng(ad.ANGLE_SEED).random((11, 400, 2, ad.TRIES))


def sourced(rec, x, plan):
    """来源：这个文件该是哪一局；提交、模型。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"arm": "A", "layout": x["layout"], "way": x["way"], "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": ad.SCENE[k], "t": None, "file": x["file"], "fixtures": "random", "start_desc": f"init_states[{e % ad.STARTS}]"}
    want |= {"batch": x["batch"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return [f"{y} 不对" for y, v in want.items() if m.get(y, "没有") != v]


def beside(layout, k, e):
    """对准的对照：J 有的用旧记录，没有的用这次补的 → (路径, 是不是旧的)。"""
    p = wt.old_path(layout, ALIGN, k, e)
    return (p, True) if p else (str(BASE / wt.one("align", layout, ALIGN, k, e)["path"]), False)


def check_group(plans, say, table, lines):
    """同一个编号的几局：读记录、核来源，照 walk_stats.check 核到底，再数成一行。遇到不过的接着核。"""
    n, owed, bad, steps, R, X, old, far, back = Counter(), Counter(), [], Counter(), {}, {}, {}, {}, []
    k, e, mine = lines[0]["instr"], lines[0]["episode"], [x["layout"] for x in lines if x["batch"] == WALK]
    # 旧记录：该配的都读进来
    for a in mine:
        for w in (ALIGN, NOW, STOP) if a == HERE else (ALIGN, NOW):
            p = wt.old_path(a, w, k, e)
            if p:
                old[a, w] = hs.load(p)
                n["旧"] += 1
                bad += [("旧记录配没配对", p, y) for y in wt.matched(old[a, w], a, w, k, e)]
    new = {}
    for x in lines:
        p = BASE / x["path"]
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        new[x["batch"], x["layout"]] = rec = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["batch"]])]
    pair = {a: old.get((a, ALIGN)) if beside(a, k, e)[1] else new.get(("align", a)) for a in mine}
    for x in lines:
        a, b = x["layout"], x["batch"]
        rec = new.get((b, a))
        if rec is None:
            continue
        if rec["meta"].get("nowhere"):
            other = pair[a] if b == WALK else new.get((WALK, a)) if b == "align" else None
            owed["摆不成"] += 1
            if other is not None:
                bad += [(rule, x["path"], y) for rule, y in wt.nowhere(rec, x, other, table)]
                n["摆不成"] += 1
            R[a, x["way"]] = rec
            continue
        T, times, own = len(rec["held"]), int(rec["sampled"].sum()), b in (WALK, wt.OFF)      # 几步、叫了几次模型，照逐步的记录数
        steps[b] += T
        partner = {"now": old[HERE, NOW]} | ({"old": old.get((a, x["way"]))} if b in (wt.OFF, wt.AGAIN) else {})
        if b == WALK:
            now = old[HERE, NOW]
            partner = {"starts": [y for y in ([pair[a], now] if a == HERE else [pair[a]]) if y is not None and not y["meta"].get("nowhere")], "now": now}
            owed.update({"起点": 1 + (a == HERE), "三样": 1, "三样 次": min(times, int(now["sampled"].sum()))})
        owed.update({"整局": b in (wt.OFF, wt.AGAIN), "摆场景": 1, "账": own, "步": T * own, "粗查": own, "超过": 1, "采样": times, "历史": times, "叫": times * own, "没停": own, "对准": not own, "随机流": not own, "挪手": 0 if own else int((rec["held"] == 1).sum()), "坏数": 1})
        got = wt.check(rec, x, partner, table)
        n.update(got["n"])
        bad += [(rule, x["path"], y) for rule, y in got["bad"]]
        if any(rule == "长度" for rule, _ in got["bad"]):
            continue
        if own and (over := wt.over_line(rec)):                     # 粗查过了线：看回放，三样都满足才是时间差
            far[x["path"]], q, told = over, BASE / "replay" / x["path"], []
            if not q.exists():
                bad.append(("补充", x["path"], "没有回放"))
            else:
                again = hs.load(q)
                d, told = wt.timing(rec, again)
                bad += [("补充", x["path"], y) for y in d + ["回放的不是这一个文件"] * (again["meta"].get("sha256") != digest_of(BASE / x["path"]))]
                n["回放"] += 1
            back += [(x["path"], *v) for v in told]
        d, many = feeds_of(say, rec, got["x"])
        n["采样"] += many
        bad += [(rule, x["path"], y) for rule, y in d]
        if b == WALK:
            R[a, WALK], X[a] = rec, got["x"]
    # 数成一行：齐了才数
    R |= {z: r for z, r in old.items()} | {(a, ALIGN): pair[a] for a in mine if pair[a] is not None}
    whole = all((a, w) in R and R[a, w] is not None for a in mine for w in (WALK, ALIGN))
    return {"n": n, "owed": owed, "bad": bad, "steps": steps, "far": far, "back": back, "row": wt.row(k, e, R, X) if whole else None}


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def recount(extra=()):
    """另写的脚本从原始记录重算 → ({数, 支, 对} 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(AGAIN), str(BASE), "--j", wt.J, *extra], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本半小时没有跑完"
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def same_value(x, y):
    """浮点数差不到 1e-9 算一样；整数、步号、过没过、说法要完全一样。分数是 [分子, 分母]，两个整数，一个都不许差。"""
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same_value, x, y))
    if isinstance(x, bool) or isinstance(y, bool) or not (isinstance(x, float) or isinstance(y, float)):
        return type(x) is type(y) and x == y
    return x is not None and y is not None and not isinstance(x, str) and not isinstance(y, str) and abs(x - y) < 1e-9


def differ(R, rows, got, far):
    """报表的每个数、逐局的每一项、粗查过了线的是哪几局哪几步，和另算的比 → (不同的数, 逐局不同的, 比了几个数, 比了几局)。只说哪一项、几个，不印数值。"""
    flat = lambda x: json.loads(json.dumps(wt.tame(x)))
    a, b = flat(wt.numbers(R)), got["数"]
    nums, each = [f"{k}：只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：不同" for k in a if k in b and not same_value(a[k], b[k])], []
    arms, G = map(flat, wt.steps_of(rows))
    for part, x in (("支", arms), ("对", G)):
        each += [f"{part}：只有一边有的 {len(set(x) ^ set(got[part]))} 个"] if set(x) != set(got[part]) else []
    both = [w for w in arms if w in got["支"]]
    each += [f"摆不摆得成：{c} 局不同"] if (c := sum((arms[w] is None) != (got["支"][w] is None) for w in both)) else []
    for i, name in enumerate(wt.ARM_SAY.values()):
        wrong = sum(not same_value(arms[w][i], got["支"][w][i]) for w in both if arms[w] and got["支"][w])
        each += [f"{name}：{wrong} 局不同"] if wrong else []
    wrong = sum(not same_value(G[w], got["对"][w]) for w in G if w in got["对"])
    each += ["粗查过了线的，两边列的不一样"] * ({p: sorted({s for s, *_ in v}) for p, v in far.items()} != got["粗查"])
    return nums, each + ([f"G：{wrong} 对不同"] if wrong else []), len(a), len(both)


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:40], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


ITEMS = (                                                           # 设计第 6 节：核什么、管哪几批，由哪几条问题管，数了哪几样
    ("2. 关着的和 J 的原位·现在、J 的对准重跑的和旧记录，整局逐位相同（off、again）", ("整局逐位相同",), ("整局",)),
    ("3. 起点、摆法、挪的向量：边走边对和同场景同编号的对准逐位相同，原位的和现在也相同；方向照公式另算；摆不成的两支都摆不成（四批）", ("起点", "摆场景"), ("起点", "摆场景", "摆不成")),
    ("4. 命令和账：策略原来的和模型那一口逐位相同；想多发、真的多发、B、w、S、永久不加逐列重算，逐位相同（off、walk）", ("命令和账",), ("账", "步")),
    ("4. 实际送进环境的：门口抄的、记下来的、重算的逐位相同；没有超过顶满，别的五维没动；控制器收到的目标粗查（off、walk）", ("送进环境的", "控制器的目标粗查"), ("账",)),
    ("4. 第几步换、第几步起永久不加、两个偏差，从真的高度、开度、爪子命令重算（off、walk）", ("什么时候换、什么时候不加",), ("账",)),
    ("4. 策略原来的命令没有一步超过 ±1（四批）", ("策略原来的超过 ±1",), ("超过",)),
    ("5. 每一次采样喂的五样，和另拼的逐位相同（四批）", ("喂的五样",), ("采样",)),
    ("5. 真的历史、当前状态没有被改过：采样以前、喂的时候（四批），叫模型以前、以后（off、walk）", ("真的历史、当前状态",), ("历史", "叫")),
    ("6. 和同编号的原位·现在比三样：第一次的手、第几个任务步、随机流，到先结束的那局最后一口为止（walk）", ("和现在比三样",), ("三样", "三样 次")),
    ("7. 没有一步是停着的（off、walk）；对准停在哪几步、每次挪手的账照 J 另推，随机流和现在相同（again、align）", ("停", "随机流"), ("没停", "对准", "挪手", "随机流")),
    ("别的：采样在第几步，坏数只在对准停步的占位上，每个记录自己前后对得上（四批）", ("长度", "采样", "非有限数", "自己前后"), ("坏数",)),
    ("1. 旧记录是该配的那一局", ("旧记录配没配对",), ("旧",)))
ROUGH = ITEMS[3][0]
MORE = "4. 补充：控制器的目标粗查过了线的，照记录的命令回放，三样都满足，查清是时间差（off、walk；数据跑完以后、看成败以前加的，见 walk.md）"
SAME = "补充. 跑数据用的程序，从跑数据的那个提交到现在一个字没变"
FAMILIAR, EACH, NUMBERS = "先拿 J 的旧记录对自己的数法：碰倒、酒瓶、五类、#7 碰着碗，和登记的逐个相同", "8. 另写的脚本逐局比：每一支的步号、碰着什么、账到了没有、距离，每一对的 G", "8. 另写的脚本从原始记录重算报表里的每一个数，四条的两端是精确分数"


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs(AFRESH)
    where = f"核的是 {BASE}（{AFRESH}、off、again、align、walk、replay）；对照是 {wt.J}"
    print(where, flush=True)
    before, many_sealed = sealed()
    X, bad, plans = wt.registered(), [], {}
    if hashlib.sha256((lambda b: b[b.index("# 边走边对（简称 N）".encode()):][:wd.DESIGN_BYTES])(wt.DOC.read_bytes())).hexdigest() != wd.DESIGN_SHA256:
        bad.append(("齐全", "walk.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in wd.BATCHES:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in X if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "几批", "不在同一个提交上"))
    groups = wt.by_id(X)
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words(), formula()), groups, chunksize=4)
    old = {p for x in X if x["batch"] == WALK for w in (ALIGN, NOW, STOP) if x["layout"] == HERE or w != STOP for p in [wt.old_path(x["layout"], w, x["instr"], x["episode"])] if p}
    many = sum(x["batch"] == WALK for x in X)
    n, owed, steps = Counter(), Counter({"旧": len(old), "逐局": 2 * many + sum("_now_" in p or "_stop_" in p for p in old)}), Counter()
    for r in res:
        bad += r["bad"]
        n.update(r["n"])
        owed.update(r["owed"])
        steps.update(r["steps"])
    gold, about = golden()
    rows, far, back = [r["row"] for r in res], {p: v for r in res for p, v in r["far"].items()}, [v for r in res for v in r["back"]]
    owed["回放"] = len(far)
    extra_ = {str(p.relative_to(BASE / "replay")) for p in (BASE / "replay").rglob("*.npz")} - set(far)
    bad += [("补充", p, "没有过线，却有回放") for p in sorted(extra_)]
    moved = untouched(plans["off"]["commit"])
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    R, nums, each, told, fits, known = None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0, True, ["有的编号不齐，没有对"]
    if all(rows):
        mine = wt.familiar(rows)
        known = [c for c in wt.KNOWN if mine[c] != wt.KNOWN[c]]
        R = wt.report(rows)
        other, x = recount(extra)
        nums, each = [x], [x]
        if other:
            nums, each, told, n["逐局"] = differ(R, rows, other, far)
        fits = all(sum(c[f"five {w}"] for w in wt.FIVE) == R["won"][z.rsplit(" ", 1)[0]]["asked"] for z, c in R["follow"].items()) and all(sum(v["第二段"][w] for w in ("n", "只有边走边对拿起来过", "只有对准拿起来过", "都没拿起来过")) == v["第一段"]["n"] for v in R["road"].values()) and len(rows) == len(groups)
    after, _ = sealed()
    short = [f"{t}：应核 {owed[x]:,}，核了 {n[x]:,}" for x, t in wt.COUNTS.items() if owed[x] != n[x]]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", wt.COUNTS[c]).group(1)
    items = [("8. 齐全：照登记的清单，每个文件一个不多一个不少；四批同一个提交，没有未提交的改动；模型、种子、起点", not by["齐全"], f"{len(X):,} 局，提交 {plans['off']['commit'][:7]}，问题 {by['齐全']}"), (FAMILIAR, not known, f"{len(wt.KNOWN)} 组，不同的 {known or 0}")]
    items += [(t, not any(by[r] for r in rules), "，".join(f"{n[c]:,} {unit(c)}" for c in counts) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    # 补充：原来那一条照样报没过；只有它的问题全是目标粗查、过线的每一局回放都满足三样，才放过
    at = next(i for i, (t, *_) in enumerate(items) if t == ROUGH)
    cleared = bool(far) and by["控制器的目标粗查"] == len(far) and not by["送进环境的"] and not by["补充"] and n["回放"] == len(far)
    if by["控制器的目标粗查"]:
        items[at] = (*items[at][:2], items[at][2] + f"，其中控制器的目标粗查 {by['控制器的目标粗查']}，见下一条补充")
    items.insert(at + 1, (MORE, not by["补充"] and (cleared or not far), f"过了线的 {len(far)} 局，回放了 {n['回放']} 局，没满足的 {by['补充']}" + ("；查清是时间差，放过" if cleared else "")))
    items += [(EACH, not each, f"{n['逐局']:,} 局，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), ("8. 每一条都核全了，一局不少；摆不成的、用不上的、配不上的也数了，加起来等于全部", not short and fits, f"{len(wt.COUNTS)} 样，少了的 {len(short)}"),
              ("2. golden 10 组不变", gold, about), (SAME, not moved, f"数据在 {plans['off']['commit'][:7]} 上跑，核对在 {batch.head()[:7]} 上；变了的 {moved or 0}"), ("1. J 的旧记录照封存清单没有变，用以前、用完以后各核一遍", not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", "补充", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok or cleared and t == ROUGH for t, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in wd.BATCHES], [[t, f"{owed[x]:,}", f"{n[x]:,}"] for x, t in wt.COUNTS.items()]
    gone = {a: [r["episode"] for r in rows if r["arms"].get(f"{b}_{WALK}", 0) is None and r["instr"] == k] for b, k in wt.CELLS for a in [wt.name(b, k)]}
    data, now = plans["off"]["commit"], batch.head()
    late = ["控制器的目标粗查过了线的（原来的 2 毫米照样算没过，照补充放过）：", "", *hs.table(["哪一局", "第几步", "哪一轴", "差，毫米", "手在那以前最后 2 个小拍走了，毫米", "那一步有没有多发"], [[p, s, j, f"{d:+.3f}", "—" if v is None else f"{v:+.3f}", "有" if a else "没有"] for p, s, j, d, v, a in back])] if back else []
    text = ["# 边走边对（N）", "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。数据在提交 {data[:7]} 上跑，核对和报表在 {now[:7]} 上。", "", f"## 核对（设计第 6 节；第 9、10 条是合成检查，见 {AFRESH}/）", "", *item_table(items), *late, "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "两支都摆不成、不进分母的编号：" + ("；".join(f"{a} {v}" for a, v in gone.items() if v) or "没有") + "。", "", *wt.lines(R), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["ok"], "commit": data, "report_commit": now, "where": where, "items": plain(items), "late": back, "counts": full, "nowhere": gone, "report": R, "predictions": wt.predictions(R), "read": wt.reading(R), "rows": rows}
    if save:
        out = BASE / "main"
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


# ======================================================================
# 假批次
# ======================================================================
SMALL = {400: 20, 200: 10, 10: 3, 3: 1, 57: 3, 111: 5, 165: 9}      # 故意弄错时用缩小的规模：每格 20 个，J 有前 10 个，关着的每条 3 个，重跑的换成 1、3、5、9 号；10 个起点，重抽 400 次


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "fixtures": "random"}


def fake_one(path, new, a, w, k, e, more):
    from cerebel.evaluation import walk_synth as syn
    save(Path(path), syn.play(ad.task(a, w, k, e), new=new), **INFO, start_desc=f"init_states[{e % ad.STARTS}]", **more)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：J 的旧记录、封存 → 四批 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import walk_synth as syn
    keep, root, said = BASE, Path(root), io.StringIO()
    starts, draws, old = (10, 400, 10) if small else (ad.STARTS, wt.DRAWS, wt.HALF)
    say = ([syn.asyn.VEC[t] for t in syn.ps.TEXTS], None)
    patch = [mock.patch.object(ad, "STARTS", starts), mock.patch.object(wt, "DRAWS", draws), mock.patch.object(wt, "HALF", old), mock.patch.object(wt, "SCALE", SMALL if small else {}), mock.patch.object(wt, "J", str(root / "J"))]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "N"
            (BASE / AFRESH).mkdir(parents=True)
            (BASE / AFRESH / "report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            X = wt.registered()
            files = {p: (x["layout"], w, x["instr"], x["episode"]) for x in X if x["batch"] == WALK for w in (ALIGN, NOW, STOP) if x["layout"] == HERE or w != STOP for p in [wt.old_path(x["layout"], w, x["instr"], x["episode"])] if p}
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.starmap(fake_one, [(p, False, *who, {"batch": p.split("/")[-3]}) for p, who in files.items()], chunksize=4)
                (root / "J.sha256").write_text("".join(f"{digest_of(p)}  {p}\n" for p in sorted(files)))
                stack.enter_context(mock.patch.multiple(wd, SEAL=str(root / "J.sha256"), SEALED=len(files), SEAL_SHA=digest_of(root / "J.sha256")))
                by = {}
                for p, (a, w, k, e) in files.items():
                    if w == ALIGN or (a, w) == (HERE, NOW):
                        by.setdefault((k, e), {})[a, w] = hs.load(p)
                stack.enter_context(mock.patch.object(wt, "KNOWN", syn.known(by.values())))      # 假的旧记录该是多少，另写的一份定
                for name in wd.BATCHES:
                    mine = [x for x in X if x["batch"] == name]
                    pool.starmap(fake_one, [(BASE / x["path"], name in (WALK, wt.OFF), x["layout"], x["way"], x["instr"], x["episode"], {"git_commit": batch.head(), "batch": name}) for x in mine], chunksize=4)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in mine], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(mine)}))
                same = same_as_old("off") and same_as_old("again")
                for x in X:                                         # 粗查过了线的：回放另存
                    if x["batch"] in (WALK, wt.OFF) and far_of(BASE / x["path"]):
                        save(BASE / "replay" / x["path"], {**syn.back(ad.task(x["layout"], x["way"], x["instr"], x["episode"]), hs.load(BASE / x["path"])), "meta": {"sha256": digest_of(BASE / x["path"])}})
            quiet = said.getvalue()
            extra = ["--starts", str(starts), "--draws", str(draws), "--n", str(SMALL[400] if small else 400), "--old", str(old)]
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, **kw)
            caught = spoils(ok) if spoil else {}                    # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 四条", "## 照第 7 节怎么读", "## 做成：九格三支", "## 做成：每一格自己的差", "## 照 J 的三条线", "## 用了几步", "## 加到了没有", "## 跟着走、合爪时、放手时", "## 用不上的局、没做成的分四样", "## 碰倒别的；目的地自己被推多远", "## 路上碰着什么，和对准配对", "## 酒瓶挪抓单列", "## 预测", "## 开销", "控制器的目标粗查过了线的", "查清是时间差，放过")
            five = went and {w: sum(c[f"five {w}"] for c in went["report"]["follow"].values()) for w in wt.FIVE}
            fine = same and went and all(x in text for x in heads) and len(went["predictions"]) == 14 and "做成" not in quiet and "没有记" in text and "nan" not in text.lower() and all(five.values()) and len(went["late"]) == (2 if small else 3) and [t for t, good, _ in went["items"] if not good] == [ROUGH]      # 过线的假记录：正式的规模里，关着的那批也有一局
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS)) + f"；五类 {five}；粗查过了线的 {len(went['late'])} 局，原来那一条照样报没过，照补充放过；跑批、逐位比的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '没有')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import walk_synth as syn
    got, me, X = {}, sys.modules[__name__], wt.registered()
    head = lambda s: next(t for t, *_ in (*ITEMS, (FAMILIAR,), (EACH,), (NUMBERS,), (MORE,)) if s in t)[:12]
    full, seal_, count, known, same, nums, source = "8. 齐全", "1. J 的旧记录", "8. 每一条都核全", FAMILIAR[:12], EACH[:12], NUMBERS[:12], head("该配的那一局")
    walk = lambda a, k, e: BASE / wt.one(WALK, a, WALK, k, e)["path"]
    a, new, off = walk(THING, 1, 3), BASE / wt.one("align", GOAL, ALIGN, 9, wt.HALF + 3)["path"], BASE / wt.one("off", HERE, NOW, 9, 2)["path"]
    again = BASE / wt.one("again", GOAL, ALIGN, 9, next(x["episode"] for x in X if x["batch"] == "again"))["path"]

    def attempt(what, paths=(), change=lambda: None, patch=contextlib.nullcontext, by="", made=()):
        """by：该抓住它的那一条，表里那一行的开头。paths：改以前先记住，试完放回去。made：试的时候多出来的，试完删掉。"""
        was, said = {p: p.read_bytes() for p in paths}, io.StringIO()
        change()
        try:
            with contextlib.redirect_stdout(said), patch():
                went = ok(save=False)
        except SystemExit as x:
            went, said = False, io.StringIO(f"| 拒绝：{str(x)[:20]} | **不通过** |")
        rows = [x.split(" | ")[0][2:] for x in said.getvalue().splitlines() if x.startswith("| ") and "| **不通过** |" in x and not (x.startswith(f"| {ROUGH}") and "；不同 2，其中控制器的目标粗查 2，" in x)]      # 假批次里本来就有 2 局过线，那一条只有它们的时候不算抓住
        got[what] = not went and any(x.startswith(by) for x in rows), [re.split("[：，；（]", x)[0] for x in rows]
        for p, y in was.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(y)
        for p in made:
            p.unlink()

    def record(p, f):
        def change():
            rec = hs.load(p)
            f(rec)
            save(p, rec)
        return [p], change

    def rewrite(p, f):
        def change():
            x = load_json(p)
            f(x)
            p.write_text(json.dumps(x))
        return [p], change
    up = lambda v: np.nextafter(v, np.asarray(9, np.asarray(v).dtype))
    # 清单、来源、旧记录
    attempt("少一个回合", [a], a.unlink, by=full)
    attempt("清单少一局，文件也少", [BASE / "walk/plan.json", a], lambda: (a.unlink(), rewrite(BASE / "walk/plan.json", lambda x: x.update(tasks=[t for t in x["tasks"] if t["file"] != f"steps/{a.name}"]))[1]()), by=full)
    attempt("没有提交干净", *record(a, lambda r: r["meta"].update(git_dirty=True)), by=full)
    attempt("几批不在同一个提交上", *rewrite(BASE / "align/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("做法拿批次名换掉了", *record(off, lambda r: r["meta"].update(way="off")), by=full)
    attempt("种子差一个", *record(new, lambda r: r["meta"].update(seed=r["meta"]["seed"] + 1)), by=full)
    j = Path(wt.old_path(THING, NOW, 1, 3))
    attempt("旧记录变了一个文件", *record(j, lambda r: r["meta"].update(别的=1)), by=seal_)
    attempt("封存清单被换掉", [Path(wd.SEAL)], lambda: Path(wd.SEAL).write_text(Path(wd.SEAL).read_text() + "\n"), by=seal_)
    # 配对
    real_old, real_side = wt.old_path, beside

    @contextlib.contextmanager
    def paired(f, side=None, blind=False):
        """旧记录的路径换掉：f(场景, 做法, 指令, 编号) → 路径，或者 None（照旧）。blind：核来源的也没看出来。"""
        with mock.patch.object(wt, "old_path", lambda *z: real_old(*z) and (f(*z) or real_old(*z))), mock.patch.object(me, "beside", side or real_side), mock.patch.object(wt, "matched", (lambda *z: []) if blind else wt.matched):
            yield
    nxt = lambda e, n: (e + 1) % n
    attempt("对准配错了编号，J 的", patch=lambda: paired(lambda b, w, k, e: real_old(b, w, k, nxt(e, wt.HALF)) if (b, w) == (THING, ALIGN) else None), by=source)
    attempt("对准配错了编号，J 的，核来源的也没看出来", patch=lambda: paired(lambda b, w, k, e: real_old(b, w, k, nxt(e, wt.HALF)) if (b, w) == (THING, ALIGN) else None, blind=True), by=head("起点、摆法"))
    attempt("现在配错了编号，核来源的也没看出来", patch=lambda: paired(lambda b, w, k, e: real_old(b, w, k, nxt(e, wt.HALF)) if (b, w) == (THING, NOW) else None, blind=True), by=same)
    attempt("拿错了对照：只停拿成了现在", patch=lambda: paired(lambda b, w, k, e: real_old(b, NOW, k, e) if w == STOP else None), by=source)
    attempt("拿错了对照：现在拿成了对准，核来源的也没看出来", patch=lambda: paired(lambda b, w, k, e: real_old(b, ALIGN, k, e) if (b, w) == (GOAL, NOW) else None, blind=True), by=same)
    many = 2 * wt.HALF

    def crossed(f):
        """补的那一半对准：每一格的文件内容整个往后错一个编号，说明里的编号也照着改掉。"""
        P = [BASE / wt.one("align", THING, ALIGN, 7, e)["path"] for e in range(wt.HALF, many)]

        def change():
            was = [hs.load(p) for p in P]
            for p, r, m in zip(P, was[1:] + was[:1], was):
                f(r["meta"], m["meta"])
                save(p, r)
        return P, change
    attempt("补的那一半对准配错了编号", *crossed(lambda m, right: m.update({x: right[x] for x in ("episode", "seed", "start", "file", "start_desc")})), by=head("起点、摆法"))
    # 少核了
    real_check, real_feeds = wt.check, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(wt, "check", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x["instr"] == 7 else y)(real_check(rec, x, *z))), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, x: ([], 0) if rec["meta"]["episode"] == 3 else real_feeds(say, rec, x)), by=count)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (r["walk_B"].__setitem__((3, 0), 0.5), r["meta"]["feeds"][-1].update(proprio="x"))), by=head("喂的五样"))
    # 记录里弄错的，在整批里也要停下
    for what, p, f, by in (("策略原来的差末位", a, lambda r: r["walk_raw"].__setitem__((5, 0), up(r["walk_raw"][5, 0])), "命令和账："), ("门口抄的差末位", a, lambda r: r["walk_sent"].__setitem__((5, 0), up(r["walk_sent"][5, 0])), "实际送进环境的"), ("记的第几步换差一步", a, lambda r: r["meta"]["walk"].update(changed=r["meta"]["walk"]["changed"] + 1), "第几步换"), ("新补的对准，策略给的有一步超过 1", new, lambda r: r["action_policy"].__setitem__((-1, 1), 1.01), "超过 ±1"),
                           ("新补的对准，喂的差末位", new, lambda r: r["fed_hand"].__setitem__((2, 1, 0), up(r["fed_hand"][2, 1, 0])), "喂的五样"), ("叫模型以后真的历史变了", a, lambda r: r["meta"]["calls"][-1].update({"hist after": "x"}), "真的历史"), ("最后一次采样的随机流", walk(HERE, 9, 3), lambda r: r["meta"]["samples"][0].update(noise="x"), "比三样"), ("新补的对准，随机流有一次不同", new, lambda r: r["meta"]["samples"][1].update(noise="x"), "没有一步是停着的"), ("新补的对准，挪手的账", new, lambda r: r["meta"]["moves"][1]["got"].__setitem__(0, r["meta"]["moves"][1]["got"][0] + 1e-9), "没有一步是停着的"),
                           ("关着的有一局差末位", off, lambda r: r["state_eef_pos"].__setitem__((-1, 0), up(r["state_eef_pos"][-1, 0])), "关着的和 J"), ("重跑的有一局差末位", again, lambda r: r["state_eef_pos"].__setitem__((-1, 0), up(r["state_eef_pos"][-1, 0])), "关着的和 J")):
        attempt(what, *record(p, f), by=head(by))
    # 数法：核对记录看不出来，靠旧数、靠另写的脚本
    table = dict(syn.COUNT_FAULTS)
    for what, by in (("第二段从拿起来那一步就看", same), ("第二段少看了一步", same), ("停着的步没有算进接触", same), ("第四条数了要抓的、目的地", known), ("碰过又回到原位的，当成没碰过", known), ("没有记的写成了 0", nums), ("没合、没拿起、没张重着数", same), ("摆不成的编号进了分母", nums), ("某一格的分母用了 200", nums), ("格与格没有等权", nums), ("重抽表第二维用错", nums), ("翻符号没有按起点整簇", nums), ("用了几步数成任务步", same), ("账用成 0.25", same)):
        few = lambda: mock.patch.object(wt, "pairs", lambda rows, k, a, b, key="success", most=None, least=0, real=wt.pairs: real(rows, k, a, b, key, most or wt.HALF))
        attempt(what, patch=few if "分母用了 200" in what else table[what], by=by)
    attempt("判据判反了", patch=lambda: mock.patch.object(wt, "passes", lambda c, i, real=wt.passes: not real(c, i)), by=nums)
    attempt("第四条看了下界", patch=lambda: mock.patch.object(wt, "tests", lambda rows, pick, real=wt.tests: (lambda C, k: ({**C, "四": dict(C["四"], hi=C["四"]["lo"])}, k))(*real(rows, pick))), by=nums)
    attempt("登记的旧数差一个", patch=lambda: mock.patch.dict(wt.KNOWN, {"酒瓶": (wt.KNOWN["酒瓶"][0], wt.KNOWN["酒瓶"][1] + 1, wt.KNOWN["酒瓶"][2])}), by=known)
    # 一局的一项、一个数差一点：主程序这边、另写的那边各来一次
    real_recount, real_row = recount, wt.row
    order = list(wt.ARM_SAY)

    def told(f):
        def g(*z):
            x, y = real_recount(*z)
            f(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", g)

    def mine(key, how, arm=f"{THING}_{WALK}"):
        def f(k, e, R, B):
            r = real_row(k, e, R, B)
            if (k, e) == (1, 3):
                r["arms"][arm][key] = how(r["arms"][arm][key])
            return r
        return lambda: mock.patch.object(wt, "row", f)
    plus = lambda v: 1 if v is None else v + 1
    line = f"{THING}_{WALK} #1 3"
    attempt("主程序里一局的换差一步", patch=mine("changed", plus), by=same)
    attempt("重算里一局的 S 第几步到差一步", patch=told(lambda x: x["支"][line].__setitem__(order.index("S2"), plus(x["支"][line][order.index("S2")]))), by=same)
    attempt("主程序里一局碰着的多了一样", patch=mine("one", lambda v: [*v, "炉子"]), by=same)
    attempt("重算里一局合爪时的距离差 1e-6 毫米", patch=told(lambda x: x["支"][line].__setitem__(order.index("reach"), x["支"][line][order.index("reach")] + 1e-6)), by=same)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=same)
    attempt("重算里一对的 G 差 1e-6", patch=told(lambda x: x["对"].update({w: v + 1e-6 for w, v in [next((w, v) for w, v in x["对"].items() if isinstance(v, float))]})), by=same)
    attempt("重算里第一条的下界，分子差 1", patch=told(lambda x: x["数"]["N tests 一 lo"].__setitem__(0, x["数"]["N tests 一 lo"][0] + 1)), by=nums)
    attempt("重算里一个中位数差 1e-6", patch=told(lambda x: x["数"].update({"N follow thing #1 walk reach mid": x["数"]["N follow thing #1 walk reach mid"] + 1e-6})), by=nums)
    # 补充：只有目标粗查能放过，而且要回放三样都满足
    fast, later = walk(GOAL, 9, 4), head("补充：控制器")
    twin = BASE / "replay" / fast.relative_to(BASE)

    def twist(f, g=lambda b: None):
        """记录和它的回放一起改；回放的校验值照改过的记录重写，只看那三样。"""
        def change():
            rec, back = hs.load(fast), hs.load(twin)
            f(rec)
            g(back)
            save(fast, rec)
            save(twin, dict(back, meta=dict(back["meta"], sha256=digest_of(fast))))
        return [fast, twin], change
    nudge = lambda key, at, by: lambda r: r[key].__setitem__(at, r[key][at] + by)
    both = lambda r: None
    attempt("补充：目标真的偏了 3 毫米，不是时间差", *twist(nudge("goal_pos", (11, 0), 0.003), nudge("goal", (11, 0), 0.003)), by=later)
    attempt("补充：回放和记录差末位", *twist(both, lambda b: b["state_obj_pos"].__setitem__((7, 1, 0), up(b["state_obj_pos"][7, 1, 0]))), by=later)
    attempt("补充：记录里的手不是 2 个小拍以前的", *twist(both, lambda b: b["hand"].__setitem__((25 * 7 - 2, 0), up(b["hand"][25 * 7 - 2, 0]))), by=later)
    attempt("补充：2 个小拍当成 1 个", patch=lambda: mock.patch.object(wt, "LATE", 1), by=later)
    attempt("补充：过了线的没有回放", [twin], twin.unlink, by=later)
    attempt("补充：回放的是别的文件", *record(twin, lambda b: b["meta"].update(sha256="x")), by=later)
    spare = BASE / "replay" / a.relative_to(BASE)
    attempt("补充：没有过线却有回放", change=lambda: save(spare, hs.load(twin)), by=later, made=[spare])
    attempt("补充：多出一局过线的，没有回放", *record(a, nudge("goal_pos", (9, 2), 0.0025)), by=later)
    attempt("补充：多出一局过线的，主程序没有列出来", *record(a, nudge("goal_pos", (9, 2), 0.0025)), patch=lambda: mock.patch.object(wt, "over_line", lambda rec, real=wt.over_line: [] if (rec["meta"]["layout"], rec["meta"]["episode"]) == (THING, 3) else real(rec)), by=same)
    attempt("补充：同一条里门口抄的也错了，不能放过", *twist(lambda r: r["walk_sent"].__setitem__((5, 0), up(r["walk_sent"][5, 0]))), by=head("实际送进环境的"))
    attempt("补充：别的条没过，不能放过", *twist(lambda r: r["meta"]["feeds"][-1].update(proprio="x")), by=head("喂的五样"))
    attempt("跑数据的程序动过", patch=lambda: mock.patch.object(me, "untouched", lambda commit: ["run 变了"]), by=SAME[:12])
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    if len({x["path"] for x in X}) != len(X):
        got["清单有重的"] = False, []
    return got


def synth():
    from cerebel.evaluation import walk_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# N：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / AFRESH / "report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / AFRESH / "report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "replay", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=wd.OUT)
    parsers["run"].add_argument("batch", choices=wd.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=wd.BATCHES)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (run(a.batch, a.jobs) if a.cmd == "run" else {"replay": replay, "verify": verify, "synth": synth}[a.cmd]()) else 1)


if __name__ == "__main__":
    main()
