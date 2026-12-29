"""看得晚、看得抖（Q）的运行入口。设计、判据、登记见 docs/gen2/late.md，跑批用的数在 evaluation/late_design.py；核对那边的清单从设计原文里读（late_stats.registered）。

    python scripts/gen2_late.py synth         # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下
    python scripts/gen2_late.py run zero      # 晚 0、抖 0、推开着的 90 局：和 P 的旧记录整局逐位比，逐局照正式的核法核；有一个数不同就停
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_late；下面几步都会核）
    python scripts/gen2_late.py run low       # 低档，3,597 回合
    python scripts/gen2_late.py run rest      # 另外六支，10,788 回合
    python scripts/gen2_late.py verify        # 从头核，出主判、高档、第五条和全部报表 → report/

输出在 runs/gen2_late/（--out 换目录），不覆盖已有的，不往旧目录里写；对照是 P、N、J 的旧记录，都只读，用以前、用完以后各照封存清单核一遍。三批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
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
from cerebel.evaluation import again_stats as gt
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import late_design as qd
from cerebel.evaluation import late_stats as qt
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import GOAL, HERE, NOW, THING
from cerebel.evaluation.batch import load_json

BASE, SEALS = Path(qd.OUT), dict(qd.SEALS)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_late")
ELSE = Path(__file__).with_name("gen2_late_recount.py")
AFTER = {"zero": (), "low": ("zero",), "rest": ("zero", "low")}      # 哪几批要先跑完
REPORT = "report"
dump = lambda x: json.dumps(wt.tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain_ = lambda items: [[a, bool(b), c] for a, b, c in items]
cells_of = lambda k: [a for a, kk in qt.CELLS if kk == k]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def digest_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else "没有"


def sealed():
    """旧记录照四份封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
    bad, many = [], 0
    with Pool(8) as pool:
        for path, (n, own) in SEALS.items():
            want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
            wrong, many = sum(a != b for a, b in zip(pool.map(digest_of, want, chunksize=64), want.values())), many + len(want)
            bad += [f"{path}：{x}" for x, no in (("清单自己变了", own != digest_of(path)), (f"有 {len(want)} 个，应为 {n}", len(want) != n), (f"变了或者没有的 {wrong} 个", wrong)) if no]
    return bad, many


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
    if name != "zero" and not first_look():
        raise SystemExit("零误差的那一批没有核过：不能往下跑")
    if name != "zero" and not golden_same()[0]:
        raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": qd.DESIGN_SHA256, "tasks": qd.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name != "zero" or first_look())


def look_one(say, turn, x):
    """零误差的一局，照正式的核法核 → [哪一条]。"""
    a, k, e = qt.where(x), x["instr"], x["episode"]
    rec, old = hs.load(BASE / x["path"]), hs.load(qt.exact_path(a, k, e))
    vec, same = vector_of(turn, a, k, e)
    got = qt.check(rec, x, old, vec)
    bad = got["bad"] + ([] if same else [("滑", "N 登记的向量和公式算的不同")]) + ([] if got["x"] is None else feeds_of(say, rec, got)[0])
    return [f"［{r}］{w}" for r, w in bad]


def first_look(say=None, n_jobs=14):
    """zero：登记的第 1～4、8 条都在里面，每次都重新核，不存结论；只印是哪一条、几局 → 全过没有。"""
    X = [x for x in qt.registered(set()) if x["see"] == qt.ZERO]
    with Pool(n_jobs) as pool:
        got = pool.map(partial(look_one, say or words(), formula()), X, chunksize=2)
    bad = [f"{x['path']}：{b[:4]}" for x, b in zip(X, got) if b]
    print(f"零误差、推开着：{len(X)} 局，有问题的 {len(bad)} 局 {bad[:3] or ''}；和 P 的旧记录整局逐位相同 {sum(not any('［零误差］' in y for y in b) for b in got)} 局", flush=True)
    return not bad and len(X) > 0


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import late as lt
    from cerebel.evaluation.pause import PauseLog
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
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
        sc = lt.place(scene, t, specs[k]["goal"], t["slide"] and lt.vector(qd.source(t)))      # 滑的向量照 P 那次的取法，中层拿不到
        log = PauseLog(sc)
        r, full = lt.run(sc, kit, t, specs[k]["text"], [s["goal"] for s in specs], scene.init_states[t["start"]], None, log)
        who = dict(info, batch=name, **t, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", fixtures="random", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        batch.save_once(out / t["file"], {**log.arrays(dict(who, **{a: b for a, b in r.items() if a not in t}, placed=sc.scene.told)), **full}, i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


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


def feeds_of(say, rec, got):
    import torch
    torch.set_num_threads(1)
    return qt.feeds(rec, got, torch.from_numpy(say[0][rec["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())


def formula():
    """挪的方向，照 J 登记的公式另算一遍。"""
    return 2 * np.pi * np.random.default_rng(ad.ANGLE_SEED).random((11, 400, 2, ad.TRIES))


def moved_in(a, k, e):
    """N 那一局登记的摆法；摆不成的是 None。"""
    with np.load(gt.n_path(a, k, e)) as z:
        m = json.loads(str(z["meta"]))
    return None if m.get("nowhere") else m["placed"]


def vector_of(turn, a, k, e):
    """这一局该滑多少：照公式另算，第几个方向看 N 那一局试了几个；和 N 登记的要逐位相同 → (向量, 对不对)。"""
    if a == HERE:
        return None, True
    p = moved_in(a, k, e)
    th = turn[k, e, int(a == GOAL)][len(p["tries"]) - 1]
    v = (ad.SHIFT * np.array([np.cos(th), np.sin(th), 0.0]))[:2].tolist()
    return v, v == p["offset"]


def nowhere(job):
    return moved_in(*job) is None


def lost_in(n_jobs=14):
    """N 摆不成的 {(场景, 指令, 编号)}，从 N 的旧记录里认。"""
    X = [(a, k, e) for a, k in qt.MOVE for e in range(qt.many_ids())]
    with Pool(n_jobs) as pool:
        return {x for x, no in zip(X, pool.map(nowhere, X, chunksize=32)) if no}


def sourced(rec, x, plan):
    """来源：这个文件该是哪一局；提交、模型。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"arm": "A", "layout": HERE, "way": x["way"], "slide": x["slide"], "after": x["after"], "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": ad.SCENE[k], "t": None, "file": x["file"], "fixtures": "random", "start_desc": f"init_states[{e % ad.STARTS}]"}
    want |= {"see": x["see"], "late": x["late"], "jitter": x["jitter"], "push": x["push"], "batch": x["batch"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return [f"{y} 不对" for y, v in want.items() if m.get(y, "没有") != v]


EXACT_LINE = lambda a: {"slide": None if a == HERE else a, "late": 0, "jitter": 0, "push": False}


def olds(k, e, lost):
    """同一个编号的旧记录 → (准的 {场景: 记录}, 几支 {名字: 一份}, N 原位那一局, 会不会重新认, 问题, 读了几局)。"""
    exact, arms, bad, n = {}, {}, [], 0
    for a in cells_of(k):
        gone = (a, k, e) in lost
        exact[a] = None if gone else hs.load(qt.exact_path(a, k, e))
        arms[qt.arm_of(a, qt.EXACT)] = None if gone else qt.arm(exact[a], qt.exact_of(exact[a]), EXACT_LINE(a))
        cold = None
        if a == HERE or e < qt.FEW:                                 # J 的现在有 400 个，比的时候只用前 200
            cold = None if gone else hs.load(qt.beside_path(a, k, e))
            arms[qt.arm_of(a, qt.COLD)] = cold and qt.brief(cold)
        for who, rec in ((qt.EXACT, exact[a]), (qt.COLD, cold)):
            if rec is not None:
                n += 1
                bad += [("旧记录配没配对", f"{who} {a} #{k} {e}", y) for y in qt.matched(rec, a, k, e, who)]
    mine = hs.load(gt.n_path(HERE, k, e))
    n += 1
    bad += [("旧记录配没配对", f"N 原位 #{k} {e}", y) for y in gt.matched(mine, HERE, gt.WALK, k, e)]
    return exact, arms, qt.brief(mine), bool(gt.replay(mine, True)["news"]), bad, n


def check_group(plans, say, turn, lost, ids):
    """同一个编号的几局：读记录、核来源，照 late_stats.check 核到底，推的那支再和不推的比，数成一行。遇到不过的接着核。ids：(指令, 编号, 清单里的几项)。"""
    k, e, X = ids
    exact, arms, mine, relearn, bad, many = olds(k, e, lost)
    n, owed, steps, whole, late4 = Counter({"旧": many, "顶": 1}), Counter({"顶": 1}), Counter(), True, {}
    for x in sorted(X, key=lambda x: x["see"] == qt.PUSH):          # 推的放最后：要和不推的比
        a, p = qt.where(x), BASE / x["path"]
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            whole = False
            continue
        rec, base = hs.load(p), exact[a]
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["batch"]])]
        vec, same = vector_of(turn, a, k, e)
        bad += [] if same else [("滑", x["path"], "N 登记的向量和公式算的不同")]
        T, times = len(rec["held"]), int(rec["sampled"].sum())      # 几步、叫了几次模型，照逐步的记录数
        steps[x["batch"]] += T
        got = qt.check(rec, x, base, vec)
        n.update(got["n"])
        bad += [(rule, x["path"], y) for rule, y in got["bad"]]
        owed.update(dict.fromkeys(("局", "账", "滑", "起点", "随机流", "停滞", "点", "超过", "没停", "坏数"), 1) | {"份": T + 1, "步": T, "成没成": T, "点 步": T, "采样": times, "历史": times, "叫": times, "随机流 次": min(times, int(base["sampled"].sum())), "零" if x["see"] == qt.ZERO else "对准": 1, "推": int(x["push"]), "对不推": int(x["see"] == qt.PUSH)})
        if got["x"] is None:
            whole = False
            continue
        owed.update({"平移": len(gt.due(rec, {"changed": got["lift"]}, x["slide"], x["after"])[0]), "推 行": int(qt.holding(rec).sum()) if x["push"] and x["late"] else 0})
        d, times, split = feeds_of(say, rec, got)
        n["采样"] += times
        bad += [(rule, x["path"], y) for rule, y in d]
        if x["see"] == "late4":
            late4[a] = rec
        if x["see"] == qt.PUSH and a in late4:
            bad += [(rule, x["path"], y) for rule, y in qt.upto(rec, late4[a], split, "推和不推", own=True)]
            n["对不推"] += 1
        if x["see"] != qt.ZERO:
            arms[qt.arm_of(a, x["see"])] = qt.arm(rec, got, x)
    for a in cells_of(k):                                           # N 摆不成的：哪一支都没有跑，记缺
        if (a, k, e) in lost:
            arms |= {qt.arm_of(a, see): None for see, v in qt.settings()[0].items() if see != qt.ZERO and e < v[3]}
    return {"n": n, "owed": owed, "bad": bad, "steps": steps, "row": {"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "n here": mine, "relearn": relearn} if whole else None}


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def recount(extra=()):
    """另写的脚本从原始记录重算 → ({数, 支} 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(ELSE), str(BASE), "--p", qt.P, "--n-root", gt.N, "--j", gt.J, *extra], capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本一小时没有跑完"
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def same_value(x, y):
    """浮点数差不到 1e-9 算一样；整数、步号、过没过、说法要完全一样。分数是 [分子, 分母]，两个整数，一个都不许差。"""
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same_value, x, y))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same_value(v, y[c]) for c, v in x.items())
    if type(x) is float and type(y) is float:
        return abs(x - y) < 1e-9
    return type(x) is type(y) and x == y


def differ(R, rows, other):
    """报表的数、逐局的每一项，和另写的比 → (数里不同的, 逐局里不同的, 几个数, 几支)。"""
    a, b = qt.numbers(R), other["数"]
    nums = [k for k in sorted({*a, *b}) if k not in a or k not in b or not same_value(a[k], b[k])]
    A, B, each = wt.tame(qt.steps_of(rows)), other["支"], []
    for z in sorted({*A, *B}):
        x, y = A.get(z, "没有"), B.get(z, "没有")
        if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            say = (*qt.BASE_KEYS, *qt.MINE_KEYS) if len(x) > 2 else ("success", "bump")
            each += [f"{z}：{qt.KEY_SAY[c]}" for c, p, q in zip(say, x, y) if not same_value(p, q)]
        elif x != y:
            each.append(f"{z}：有没有这一支")
    return nums, each, len(b), len(B)


def cost(name, steps):
    q = [json.loads(x) for x in (BASE / name / "queue.jsonl").read_text().splitlines()]
    return [name, f"{len(load_json(BASE / name / 'plan.json')['tasks']):,}", f"{steps:,}", max(x["jobs"] for x in q), f"{sum(x['wall'] for x in q):.0f}", f"{sum(p.stat().st_size for p in (BASE / name).rglob('*')) / 1e6:.0f}"]


def refuse(items, bad):
    print("\n".join(item_table(items)), *(["有问题的（前 12 条）："] + [f"- {x}" for x in bad[:12]] if bad else []), "", "核对没有全过：停。没有写报表", sep="\n")
    return False


THREE = "（zero、low、rest）"
ITEMS = (                                                           # (核对表里一行, 收哪几条的问题, 核了多少看哪几样)
    ("1. 旧记录是该配的那一局：准（P、N）、外面的参照（P 的冻结、J 的现在）", ("旧记录配没配对",), ("旧",)),
    ("2. 零误差、推开着的，和 P 的旧记录整局逐位相同（zero）", ("零误差",), ("零",)),
    (f"3. 看到的：每一份报告七项从真的状态和另造的抖另拼，摘要、位置逐位相同，没采样的步也比；晚几步、抖几毫米、抖的表和登记的一样{THREE}", ("看到的",), ("局", "份")),
    (f"3. 历史、当前状态就是看到的那一份，采样以前、喂的时候、叫模型以前、以后都没有被改过{THREE}", ("真的历史、当前状态",), ("历史", "叫")),
    (f"4. 账、门、认、什么时候换、什么时候不加，从看到的和策略原来的命令逐列重算，逐位相同{THREE}", ("命令和账", "门和认", "什么时候换、什么时候不加"), ("账", "步")),
    (f"4. 实际送进环境的：门口抄的、记下来的、重算的逐位相同；没有超过顶满，别的五维没动{THREE}", ("送进环境的",), ("账",)),
    (f"4. 每一次采样喂的五样，从看到的历史另拼，逐位相同；推的拿推出来的那一份拼{THREE}", ("喂的五样",), ("采样",)),
    (f"5. 真的拿起来、该滑哪几步、为什么停，从真的状态和执行过的命令另推；滑多少照公式另算；每次平移前后的整份状态逐位核{THREE}", ("滑",), ("滑", "平移")),
    ("6. 随手推：哪几步算拿着，从手自己的记录另算，一步不差；推出来的位置差不到 1e-9 毫米，朝向差不到 1e-9 弧度；没推的逐位是看到的；采样那两帧各推了没有、喂的变了没有（zero、rest 里推的那支）", ("随手推",), ("推", "推 行")),
    ("6. 推和不推的同编号，喂的第一次真的不同以前逐位相同；从来没有不同的整局相同（rest 里推的那支）", ("推和不推",), ("对不推",)),
    ("7. 每一支和准的同编号，喂的、账第一次不同以前，真的状态、命令、账、喂的逐位相同；比到第几步见报表（low、rest）", ("分开以前和准的",), ("对准",)),
    (f"7. 开局的状态、种子、滑的向量，和准的同编号逐位相同{THREE}", ("起点",), ("起点",)),
    (f"随机流、采样在第几个任务步，和准的同编号，两边都有的每一次都相同{THREE}", ("随机流",), ("随机流", "随机流 次")),
    (f"8. 没有一步是停着的，held 全程是 0{THREE}", ("停",), ("没停",)), (f"8. 策略原来的命令没有一步超过 ±1{THREE}", ("策略原来的超过 ±1",), ("超过",)),
    (f"8. 控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前那个点，每一步每一轴差不到 1e-9 毫米{THREE}", ("控制器的点",), ("点", "点 步")),
    (f"判成没成照真的：中层那边判的，和外面照真的场景每一步另读的一样{THREE}", ("判成没成",), ("成没成",)), (f"中层自己报的停滞，和照看到的另算的一样（登记补的读法 1）{THREE}", ("停滞",), ("停滞",)),
    (f"别的：采样在第几步，没有坏数，每个记录自己前后对得上{THREE}", ("采样", "非有限数", "自己前后", "长度", "摆场景"), ("坏数",)))
FULL = "9. 齐全：照登记的清单，每个文件一个不多一个不少；三批同一个提交，没有未提交的改动；模型、种子、起点"
FAMILIAR, EACH, NUMBERS = "先拿旧记录对自己的数法：P 主要的更新、N 原位、J 原位照现在做成几局；N 的原位照 P 重算，会重新认的只有 #9 的 91 号", "9. 另写的脚本逐局比：每一支的步号、账、门、认、响应、推的、碰着什么，准和外面的参照也比", "9. 另写的脚本从原始记录重算报表里的每一个数，判据的两端是精确分数"
WHOLE_, GOLD, OLDS = "9. 每一条都核全了，一局不少；对数和登记的一样；五类加起来等于全部", "1. golden 10 组不变", "1. P、N、J 的旧记录照封存清单没有变，用以前、用完以后各核一遍"
PAIRS = {"一": 1600, "二": 1997, "三": 3597, "高一": 800, "高二": 998, "高三": 1798, "五": 1798}      # 登记 g


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、{'、'.join(qd.BATCHES)}）；准是 {qt.P} 和 {gt.N}，外面的参照另用 {gt.J}"
    print(where, flush=True)
    before, many_sealed = sealed()
    lost = lost_in(n_jobs)
    X, bad, plans = qt.registered(lost), [], {}
    if hashlib.sha256((lambda b: b[b.index("# 看得晚、看得抖（简称 Q）".encode()):][:qd.DESIGN_BYTES])(qt.DOC.read_bytes())).hexdigest() != qd.DESIGN_SHA256:
        bad.append(("齐全", "late.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in qd.BATCHES:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in X if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "几批", "不在同一个提交上"))
    by_id = {(k, e): [] for k in qt.INSTR for e in range(qt.many_ids())}
    for x in X:
        by_id[x["instr"], x["episode"]].append(x)
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words(), formula(), lost), [(*z, v) for z, v in by_id.items()], chunksize=2)
    size, near, few = qt.settings()[0], qt.many_ids(), qt.FEW
    gone = lambda n: sum(e < n for *_, e in lost)
    owed, n, steps = Counter({"旧": 9 * near - gone(near) + 4 * near + 5 * few - gone(few) + 4 * near, "逐局": 9 * near + 4 * near + 5 * few + 9 * sum(v[3] for s, v in size.items() if s != qt.ZERO)}), Counter(), Counter()
    for r in res:
        bad += r["bad"]
        n.update(r["n"])
        owed.update(r["owed"])
        steps.update(r["steps"])
    gold, about = golden()
    rows = [r["row"] for r in res]
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    R, nums, each, told, fits, known = None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0, True, ["有的编号不齐，没有对"]
    if all(rows):
        relearn = [[r["instr"], r["episode"]] for r in rows if r["relearn"]]
        mine = qt.familiar(rows, relearn)
        known = [c for c in qt.KNOWN if mine[c] != qt.KNOWN[c]]
        R = qt.report(rows, relearn)
        other, x = recount(extra)
        nums, each = [x], [x]
        if other:
            nums, each, told, n["逐局"] = differ(R, rows, other)
        five = all(sum(c[f"five {w}"] for w in wt.FIVE) == (near if z.endswith(qt.EXACT) else size[z.split()[-1]][3]) for z, c in R["cells"].items())
        fits = five and {i: R["tests"][i]["n"] for i in qt.LINE} == PAIRS and all(v["n"] == R["tests"][f"{qt.TIERS[z.split()[0]][0]} {'九格' if '碰倒' in z else z.split()[1]}"]["n"] for z, v in R["cross"].items()) and len(rows) == len(by_id)
    after, _ = sealed()
    short = [f"{t}：应核 {owed[x]:,}，核了 {n[x]:,}" for x, t in qt.COUNTS.items() if owed[x] != n[x]]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", qt.COUNTS[c]).group(1)
    items = [(FULL, not by["齐全"], f"{len(X):,} 局，提交 {plans[qd.BATCHES[0]]['commit'][:7]}，问题 {by['齐全']}"), (FAMILIAR, not known, f"{len(qt.KNOWN)} 组，{n['顶']:,} 局重算；不同的 {known or 0}")]
    items += [(t, not any(by[r] for r in rules), "，".join(f"{n[c]:,} {unit(c)}" for c in counts) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 支，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), (WHOLE_, not short and fits, f"{len(qt.COUNTS)} 样，少了的 {len(short)}"), (GOLD, gold, about), (OLDS, not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in qd.BATCHES], [[t, f"{owed[x]:,}", f"{n[x]:,}"] for x, t in qt.COUNTS.items()]
    absent, commit = {qt.name(a, k): sorted(e for b, kk, e in lost if (b, kk) == (a, k)) for a, k in qt.MOVE}, plans[qd.BATCHES[0]]["commit"]
    text = ["# 看得晚、看得抖（Q）", "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。三批、合成检查、核对、报表都在提交 {commit[:7]} 上（报表在 {batch.head()[:7]}）。", "", "## 核对（设计第 6 节；第 10、11 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "N 摆不成、哪一支都不跑、不进分母的编号：" + ("；".join(f"{a} {v}" for a, v in absent.items() if v) or "没有") + "。", "", *qt.lines(R), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["main"], "commit": commit, "report_commit": batch.head(), "where": where, "items": plain_(items), "counts": full, "nowhere": absent, "report": R, "predictions": qt.predictions(R), "read": qt.reading(R), "rows": rows}
    if save:
        out = BASE / REPORT
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


# ======================================================================
# 假批次
# ======================================================================
SMALL = {400: 20, 200: 10, 100: 6, 10: 3}                           # 故意弄错时用缩小的规模：每格 20 个，前 10 个各支都有，零误差的 3 个；10 个起点，重抽 400 次
INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "fixtures": "random"}


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_old(path, which, a, k, e, way):
    from cerebel.evaluation import late_synth as syn
    save(path, (syn.old_p if which == "P" else syn.old_n).__wrapped__(a, k, e, way), **INFO, start_desc=f"init_states[{e % ad.STARTS}]")


def fake_new(path, x, more, **kw):
    from cerebel.evaluation import late_synth as syn
    vec = kw.pop("vec", None) or (x["slide"] and moved_in(x["slide"], x["instr"], x["episode"])["offset"])
    save(path, syn.play(x, vec=vec, **kw), **INFO, start_desc=f"init_states[{x['episode'] % ad.STARTS}]", **more)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：P、N、J 的旧记录，封存 → 三批 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import late_synth as syn
    keep, root, said, me = BASE, Path(root), io.StringIO(), sys.modules[__name__]
    size = lambda n: SMALL[n] if small else n
    say = ([syn.asyn.VEC[t] for t in syn.ps.TEXTS], None)
    scale = SMALL if small else {}
    patch = [mock.patch.object(ad, "STARTS", 10 if small else ad.STARTS), mock.patch.object(wt, "DRAWS", 400 if small else wt.DRAWS), mock.patch.object(wt, "HALF", size(200)), mock.patch.object(gt, "FEW", size(200)), mock.patch.object(qt, "FEW", size(200)), mock.patch.object(gt, "SCALE", scale), mock.patch.object(qt, "SCALE", scale), mock.patch.object(gt, "N", str(root / "N")), mock.patch.object(gt, "J", str(root / "J")), mock.patch.object(qt, "P", str(root / "P")), syn.door()]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "Q"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            ids = [(a, k, e) for a, k in qt.CELLS for e in range(size(400))]
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.starmap(fake_old, [(gt.n_path(*i), "N", *i, gt.WALK) for i in ids] + [(qt.beside_path(*i), "J", *i, NOW) for i in ids if i[0] == HERE], chunksize=4)
                lost = lost_in()
                pool.starmap(fake_old, [(qt.exact_path(*i), "P", *i, gt.AGAIN) for i in ids if i not in lost and (i[0] != HERE or i[2] < size(100))] + [(qt.beside_path(*i), "P", *i, gt.WALK) for i in ids if i[0] != HERE and i not in lost and i[2] < size(200)], chunksize=4)
                seals = {}
                for name in ("P", "N", "J"):
                    mine = sorted(str(p) for p in (root / name).rglob("*.npz"))
                    own = root / f"{name}.sha256"
                    own.write_text("".join(f"{digest_of(p)}  {p}\n" for p in mine))
                    seals[str(own)] = (len(mine), digest_of(own))
                stack.enter_context(mock.patch.object(me, "SEALS", seals))
                many, few = (9 * size(v) - sum(e < size(v) for *_, e in lost) for v in (400, 200))
                stack.enter_context(mock.patch.object(me, "PAIRS", {"一": 4 * size(400), "二": many - 4 * size(400), "三": many, "高一": 4 * size(200), "高二": few - 4 * size(200), "高三": few, "五": few}))      # 假世界摆不成的编号和真的不一样
                stack.enter_context(mock.patch.object(qt, "KNOWN", known(pool, ids, lost)))      # 假的旧记录该是多少，另数一份
                X = qt.registered(lost)
                for name in qd.BATCHES:
                    mine = [x for x in X if x["batch"] == name]
                    pool.starmap(fake_new, [(BASE / x["path"], x, {"git_commit": batch.head(), "batch": name}) for x in mine], chunksize=4)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in mine], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(mine)}))
                same = first_look(say)
            quiet = said.getvalue()
            extra = ["--starts", str(ad.STARTS), "--draws", str(wt.DRAWS), "--n", str(size(400)), "--few", str(size(200)), "--still", str(size(100)), "--doors", str(syn.syn.SMALL), str(gt.BY_GOAL)]
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, **kw)
            caught = spoils(ok, X, lost) if spoil else {}           # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / REPORT / "report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            R = went and went["report"]
            total = lambda key: sum(c.get(key, 0) for c in R["cells"].values())
            seen = went and {**{f"五类 {w}": total(f"five {w}") for w in wt.FIVE}, **{w: total(w) for w in qt.WHO_LIFTED}, "拆不开的": total("carry unsplit"), "先松手才认的": total("let first"), "停滞，照真的": total("stall"), "停滞，中层报的": total("said"), "推了": R["push"]["九格"]["steps"], "推了进采样": R["push"]["九格"]["fed"], "喂的变了": R["push"]["九格"]["changed"], "说拿着它却没动": R["push"]["九格"]["still"]}
            fine = same and went and all(x in text for x in (*syn.HEADS, "## 开销")) and len(went["predictions"]) == 14 and "做成" not in quiet and "nan" not in text.lower() and all(seen.values()) and all(good for _, good, _ in went["items"])
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS)) + f"；走到过的 {seen}；跑批、逐局核的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '没有')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


def known_one(path):
    m = hs.load(path)
    return bool((m["own"] == 1).any())


def known(pool, ids, lost):
    """假的旧记录里各做成几局，会重新认的是哪几局 → 同 late_stats.KNOWN 的样子。"""
    count = lambda paths: (lambda v: (sum(v), len(v)))(pool.map(known_one, paths, chunksize=16))
    here = [i for i in ids if i[0] == HERE]
    return {"P 主要的更新": {qt.cell_of(a, k): count([qt.exact_path(*i) for i in ids if i[:2] == (a, k) and i not in lost]) for a, k in qt.MOVE}, "N 原位": count([gt.n_path(*i) for i in here]), "J 原位照现在": count([qt.beside_path(*i) for i in here]), "会重新认的": [[k, e] for (_, k, e), no in zip(here, pool.map(relearns, [gt.n_path(*i) for i in here], chunksize=16)) if no]}


def relearns(path):
    return bool(gt.replay(hs.load(path), True)["news"])


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok, X, lost):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import late_synth as syn
    got, me = {}, sys.modules[__name__]
    head = lambda s: next(t for t in (*(t for t, *_ in ITEMS), FULL, FAMILIAR, EACH, NUMBERS, WHOLE_, OLDS) if s in t)[:14]
    full, olds_, known_, each, nums, count, source = map(head, ("9. 齐全", "照封存清单没有变", "对自己的数法", "逐局比", "报表里的每一个数", "每一条都核全了", "该配的那一局"))
    nil, given, hist, gate, sent, fed, slid, carry, pair, part, start, stream, still_, big, point, won, stall, other = map(head, ("整局逐位相同（zero）", "看到的：每一份", "历史、当前状态就是", "账、门、认、什么时候换", "实际送进环境的", "喂的五样", "真的拿起来", "随手推：哪几步", "推和不推的同编号", "每一支和准的同编号", "开局的状态、种子", "随机流、采样在", "停着的", "超过 ±1", "第一个小拍以前那个点", "判成没成照真的", "中层自己报的停滞", "没有坏数"))
    find = lambda see, a, k, e: next(x for x in X if (x["see"], qt.where(x), x["instr"], x["episode"]) == (see, a, k, e))
    A, B, C, D = find("low", THING, 1, 3), find("high", GOAL, 9, 3), find("push4", GOAL, 9, 3), find("late4", GOAL, 9, 3)
    a, b, c, d = (BASE / x["path"] for x in (A, B, C, D))
    calm = BASE / find(qt.ZERO, THING, 2, 2)["path"]

    def attempt(what, paths=(), change=lambda: None, patch=contextlib.nullcontext, by="", made=()):
        """by：该抓住它的那一条，表里那一行的开头。paths：改以前先记住，试完放回去。made：试的时候多出来的，试完删掉。"""
        was, said = {p: Path(p).read_bytes() for p in paths}, io.StringIO()
        change()
        try:
            with contextlib.redirect_stdout(said), patch():
                went = ok(save=False)
        except SystemExit as x:
            went, said = False, io.StringIO(f"| 拒绝：{str(x)[:20]} | **不通过** |")
        rows = [x.split(" | ")[0][2:] for x in said.getvalue().splitlines() if x.startswith("| ") and "| **不通过** |" in x]
        got[what] = not went and any(x.startswith(by) for x in rows), [re.split("[：，；（]", x)[0] for x in rows]
        for p, y in was.items():
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            Path(p).write_bytes(y)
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

    def again(x, **kw):
        """这一局重跑一遍，跑的时候就弄错。"""
        return [BASE / x["path"]], lambda: fake_new(BASE / x["path"], x, {"git_commit": batch.head(), "batch": x["batch"]}, **kw)
    up = lambda v: np.nextafter(v, np.asarray(9, np.asarray(v).dtype))
    nudge = lambda key, at, how=up: lambda r: r[key].__setitem__(at, how(r[key][at]))
    meta = lambda f: lambda r: f(r["meta"])
    # 清单、来源、旧记录
    attempt("少一个回合", [a], a.unlink, by=full)
    attempt("清单少一局，文件也少", [BASE / "rest/plan.json", b], lambda: (b.unlink(), rewrite(BASE / "rest/plan.json", lambda x: x.update(tasks=[t for t in x["tasks"] if t["file"] != B["file"]]))[1]()), by=full)
    attempt("没有提交干净", *record(a, meta(lambda m: m.update(git_dirty=True))), by=full)
    attempt("几批不在同一个提交上", *rewrite(BASE / "low/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("两支的文件调了个儿", [c, d], lambda: (lambda p, q: (c.write_bytes(q), d.write_bytes(p)))(c.read_bytes(), d.read_bytes()), by=full)
    ghost = BASE / "low/steps/grab10_low_i01_ep017.npz"             # N 摆不成的
    attempt("摆不成的编号也跑了，没有记缺", [BASE / "low/plan.json"], lambda: (save(ghost, hs.load(a)), rewrite(BASE / "low/plan.json", lambda x: x["tasks"].append({"file": f"steps/{ghost.name}"}))[1]()), by=full, made=[ghost])
    for what, p in (("P 的更新", qt.exact_path(THING, 1, 3)), ("P 的冻结", qt.beside_path(GOAL, 9, 3)), ("N 的原位", gt.n_path(HERE, 9, qt.FEW)), ("J 的现在", qt.beside_path(HERE, 9, 1))):
        attempt(f"旧记录变了一个文件，{what}", *record(p, meta(lambda m: m.update(别的=1))), by=olds_)
    attempt("封存清单被换掉", [next(iter(SEALS))], lambda: Path(next(iter(SEALS))).write_text(Path(next(iter(SEALS))).read_text() + "\n"), by=olds_)
    # 配对
    paths = qt.exact_path

    @contextlib.contextmanager
    def paired(which, blind):
        """准的某一种场景，前几个配成下一个编号的。blind：核来源的也没看出来。"""
        with mock.patch.object(qt, "exact_path", lambda a, k, e: paths(a, k, (e + 1) % 5 if a == which and e < 5 else e)), mock.patch.object(qt, "matched", (lambda *z: []) if blind else qt.matched):
            yield
    attempt("准的配错了编号", patch=lambda: paired(HERE, False), by=source)
    attempt("准的配错了编号，核来源的也没看出来", patch=lambda: paired(GOAL, True), by=start)
    attempt("原位的准，前几个也拿了 N 的", patch=lambda: mock.patch.object(qt, "exact_path", lambda a, k, e: gt.n_path(a, k, e) if a == HERE else paths(a, k, e)), by=source)
    attempt("外面的参照配成了准", patch=lambda: mock.patch.object(qt, "beside_path", lambda a, k, e, real=qt.beside_path: real(a, k, e) if a == HERE else paths(a, k, e)), by=source)
    # 跑的时候就弄错
    M = {what: (pairs, where) for what, pairs, _, where in syn.MUTANTS}
    for what, x, by in (("手也晚了", D, given), ("判成没成用了看到的", D, won), ("少晚一步", A, given), ("几份报告共用一个抖", B, given), ("各支用了不同的抖", B, given), ("只弄错没有采样到的那几帧", D, given), ("抖动了策略的随机数", B, stream), ("推的时候账也改了", C, given), ("没拿着也推", C, carry)):
        attempt(f"跑的时候：{what}", *again(x, how=syn.mutant(*M[what][0])), by=by)
    attempt("跑的时候：晚 0 还推", *again(find(qt.ZERO, GOAL, 9, 1), how=syn.mutant(*M["晚 0 还推"][0])), by=carry)
    attempt("滑的向量拿了别的编号的", *again(A, vec=[0.0, 0.05]), by=slid)
    # 记录里弄错的，在整批里也要停下
    for what, p, g, by in (("零误差的有一局差末位", calm, nudge("state_eef_pos", (-1, 0)), nil), ("零误差的，meta 多了一项", calm, meta(lambda m: m.update(别的=1)), nil), ("没采样的那一份报告，摘要不同", b, nudge("late_given", (12, 4), lambda v: "x"), given), ("记下来的标记点差末位", a, nudge("late_sites", (5, 0, 0)), given), ("历史变了", a, meta(lambda m: m["calls"][-1].update({"hist after": "x"})), hist), ("认的在哪差末位", a, nudge("again_seen", (12, 0)), gate), ("账差末位", b, nudge("walk_S", (9, 1)), gate), ("门口抄的差末位", a, nudge("walk_sent", (5, 0)), sent), ("喂的差末位", d, nudge("fed_things", (2, 1, 0, 0)), fed), ("平移以后差末位", b, nudge("slide_after", (3, 10)), slid),
                           ("推出来的位置差 2e-9 毫米", c, lambda r: r["late_fwd_pos"].__setitem__((np.flatnonzero(r["late_hold"])[0], 0), r["late_fwd_pos"][np.flatnonzero(r["late_hold"])[0], 0] + 2e-12), carry), ("推的那支，分开以前的状态差末位", c, nudge("state_eef_quat", (3, 1)), pair), ("只晚的那支，分开以前的状态差末位", d, nudge("state_eef_quat", (3, 1)), part), ("起点，爪子的内部目标", b, nudge("gripper_action_start", (0,)), start), ("后来有一次采样的随机流不同", a, meta(lambda m: m["samples"][5].update(noise="x")), stream), ("有一步记成停着的", a, nudge("held", 30, lambda v: 1), still_), ("策略原来的有一步超过 1", b, nudge("walk_raw", (-1, 0), lambda v: np.float32(1.01)), big), ("控制器的点差 2e-9 毫米", b, nudge("again_point", (7, 1), lambda v: v + 2e-12), point), ("照真的场景读的成立不同", a, nudge("late_won", 30, lambda v: not v), won), ("中层报的停滞多了一次", a, meta(lambda m: m["events"].insert(0, {"kind": "stalled", "step": 41})), stall), ("看到的有坏数", b, nudge("late_things", (3, 0, 0), lambda v: np.nan), other)):
        attempt(what, *record(p, g), by=by)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (nudge("walk_B", (3, 0))(r), r["meta"]["feeds"][-1].update(proprio="x"))), by=fed)
    # 少核了
    check_, feeds_ = qt.check, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(qt, "check", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x["instr"] == 7 else y)(check_(rec, x, *z))), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, x: ([], 0, None) if rec["meta"]["episode"] == 3 else feeds_(say, rec, x)), by=count)
    # 数法：核对记录看不出来，靠旧数、靠另写的脚本
    table = dict(syn.COUNT_FAULTS)
    for what, by in (("账取命令执行以后", each), ("没认的看成了看到的减认的", each), ("张爪看中层换过以后的", each), ("碰倒用了看到的", each), ("没动也认，拿看到的去量", each), ("响应从开局那份报告数", each), ("响应的滞后差一步", each), ("停滞拿了中层自己报的", each), ("停滞没看东西动没动", each), ("推的窗到中层换过以后张爪为止", each), ("说拿着它却没动，没看它动没动", each), ("主判拿高档去比", nums), ("准的配成了冻结", nums), ("第五条减成了准", nums), ("交互少减了一项", nums), ("没有已认值的当成了 0", nums), ("响应：每局先除再平均", nums), ("推的，按看到的拿起来分开", nums), ("摆不成的编号进了分母", nums), ("五类重着数", nums), ("碰倒的看了下界", nums)):
        attempt(what, patch=table[what], by=by)

    def mixed(rows, relearn, real=qt.report):
        with mock.patch.object(qt, "FEW", 10 ** 6):
            return real(rows, relearn)
    attempt("400 个和前 200 个混了", patch=lambda: mock.patch.object(qt, "report", mixed), by=nums)
    attempt("重抽表用了 P 的种子", patch=lambda: mock.patch.object(qt, "SEED_DRAW", gt.SEED_DRAW), by=nums)
    attempt("格与格没有等权", patch=dict(syn.ws.COUNT_FAULTS)["格与格没有等权"], by=nums)
    attempt("判据判反了", patch=lambda: mock.patch.object(qt, "passes", lambda c, i, real=qt.passes: not real(c, i)), by=nums)
    attempt("登记的旧数差一个", patch=lambda: mock.patch.dict(qt.KNOWN, {"J 原位照现在": (qt.KNOWN["J 原位照现在"][0] + 1, qt.KNOWN["J 原位照现在"][1])}), by=known_)
    attempt("会重新认的多出一局", patch=lambda: mock.patch.dict(qt.KNOWN, {"会重新认的": qt.KNOWN["会重新认的"][1:]}), by=known_)
    # 一局的一项、一个数差一点：主程序这边、另写的那边各来一次
    recount_, arm_ = recount, qt.arm

    def told(f):
        def g(*z):
            x, y = recount_(*z)
            f(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", g)

    def mine(key, how):
        def f(rec, x, line):
            y = arm_(rec, x, line)
            if (line.get("see"), line["slide"], rec["meta"]["instr"], rec["meta"]["episode"]) == ("low", THING, 1, 3):
                y[key] = how(y[key])
            return y
        return lambda: mock.patch.object(qt, "arm", f)
    line, order = "thing_low #1 3", [*qt.BASE_KEYS, *qt.MINE_KEYS]
    bump = lambda c, how: lambda x: x["支"][line].__setitem__(order.index(c), how(x["支"][line][order.index(c)]))
    attempt("主程序里一局认了几次差一", patch=mine("news", lambda v: [v[0] + 1, v[1]]), by=each)
    attempt("主程序里一局第几步分开差一步", patch=mine("part", lambda v: (v or 0) + 1), by=each)
    attempt("主程序里一局碰着的多了一样", patch=mine("one", lambda v: [*v, "炉子"]), by=each)
    attempt("重算里一局的响应差 1e-6", patch=told(bump("resp", lambda v: [[v[0][0] + 1e-6, *v[0][1:]], v[1]])), by=each)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=each)
    attempt("重算里第一条的下界，分子差 1", patch=told(lambda x: x["数"]["Q tests 一 lo"].__setitem__(0, x["数"]["Q tests 一 lo"][0] + 1)), by=nums)
    attempt("重算里一个中位数差 1e-6", patch=told(lambda x: x["数"].update({"Q cells thing #1 low hand": x["数"]["Q cells thing #1 low hand"] + 1e-6})), by=nums)
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    return got


def synth():
    from cerebel.evaluation import late_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# Q：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain_(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=qd.OUT)
    parsers["run"].add_argument("batch", choices=qd.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=qd.BATCHES)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (run(a.batch, a.jobs) if a.cmd == "run" else {"verify": verify, "synth": synth}[a.cmd]()) else 1)


if __name__ == "__main__":
    main()
