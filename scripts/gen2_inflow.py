"""接进流程（R）的运行入口。设计、判据、登记见 docs/gen2/in_flow.md，跑批用的数在 evaluation/inflow_design.py；核对那边的清单从设计原文里读（inflow_stats.registered）。

    python scripts/gen2_inflow.py synth          # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下
    python scripts/gen2_inflow.py run off        # 甲：关着，重放旧入口的 90 局；有一个数不同就停
    python scripts/gen2_inflow.py run single     # 甲：开着，放进 P 的接线，140 局；同上
    python scripts/gen2_inflow.py run apart      # 甲：开着，不在表里的 30 局；同上
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_inflow；下面几步都会核）
    python scripts/gen2_inflow.py run calm       # 乙：什么都没挪，3,600 局
    python scripts/gen2_inflow.py run moved      # 乙：挪了 5 厘米，3,000 局
    python scripts/gen2_inflow.py verify         # 从头核，出七条、第六条和全部报表 → report/

输出在 runs/gen2_inflow/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录都只读，用以前、用完以后各照封存清单核一遍。五批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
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
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH, ROOT, Config
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation import inflow_stats as ft
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.batch import load_json

BASE, SEALS = Path(nd.OUT), dict(nd.SEALS)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_inflow")
ELSE = Path(__file__).with_name("gen2_inflow_recount.py")
AFTER = {"off": (), "single": ("off",), "apart": ("off", "single"), "calm": nd.FIRST, "moved": (*nd.FIRST, "calm")}      # 哪几批要先跑完
REPORT = "report"
dump = lambda x: json.dumps(wt.tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain_ = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def digest_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else "没有"


def sealed():
    """旧记录照五份封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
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
def meta_of(path):
    with np.load(path) as z:
        return json.loads(str(z["meta"]))


def tasks_of(name):
    """清单。off 的种子、起点、时刻表照旧入口那次的记录，写进 plan.json，跑之前就定了。"""
    if name != "off":
        return nd.tasks(name)
    return [dict(t, **{k: m[k] for k in ("seed", "start", "times")}) for t in nd.tasks(name) for m in [meta_of(t["old"])]]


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
    if not all([first_look(x) for x in AFTER[name] if x in nd.FIRST]):
        raise SystemExit("甲没有核过：不能往下跑")
    if name not in nd.FIRST and not golden_same()[0]:
        raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": nd.DESIGN_SHA256, "tasks": tasks_of(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name not in nd.FIRST or first_look(name))


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import again as ag
    from cerebel.evaluation import inflow as nf
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.entry_rig import CARDS, UPPER, teach
    from cerebel.evaluation.memory_run import sha
    from cerebel.evaluation.pickwait_design import SCENE
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t.get("scene", SCENE))
    if not todo:
        return
    kit, specs, info = batch.rig()
    goals, scene, at, demos = [s["goal"] for s in specs], None, None, None
    with tempfile.TemporaryDirectory() as d:
        root = teach(d)                                             # 每个进程现造一份口令和卡片，内容记进每个记录
        memory = {"upper": sha(root / UPPER), **{p.stem: sha(p) for p in sorted((root / CARDS).glob("*.json"))}}
        for t in todo:
            t0, k = time.time(), t.get("instr", SCENE)
            if specs[k]["task_id"] != t.get("scene", specs[SCENE]["task_id"]):
                raise SystemExit("指令与编号、场景对不上")
            if at != specs[k]["task_id"]:
                if scene is not None:
                    scene.close()
                scene, at, demos = LiberoGoalScene(specs[k]["task_id"], substeps=True), specs[k]["task_id"], None
            if name == "apart" and k == 4 and demos is None:
                demos = sg.demo_starts(scene, kit.cfg)
            starts = demos if name == "apart" and k == 4 else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
            if len(starts) != ad.STARTS:
                raise SystemExit(f"{t['file']} 有 {len(starts)} 个起点，应为 {ad.STARTS}")
            init, desc, fixtures = starts[t["start"]]
            more = {}
            if name == "off":
                sc = nf.Glide(scene)
                log = nf.FlowLog(sc, kit.goals)
                r, full = nf.again(sc, kit, root, t["times"], init, t["seed"], log)
                more = {"memory": memory}
            elif name == "single":
                sc = ag.place(scene, t, specs[k]["goal"], t["slide"] and ag.vector(f"{nd.N}/walk/steps/{t['slide']}_walk_i{k:02d}_ep{t['episode']:03d}.npz"))
                log = nf.BasicLog(sc)
                r, full = nf.single(sc, kit, t, specs[k]["text"], goals, init, log)
            elif name == "apart":
                sc = nf.Glide(scene)
                log = nf.BasicLog(sc)
                r, full = nf.apart(sc, kit, t, specs[k]["text"], goals, init, fixtures, log)
            else:
                c = nd.CELLS[name][t["cell"]]
                sc = nf.place(scene, t, specs[k]["goal"], c.slide and ag.vector(nd.source(c, t["episode"])))      # 滑的向量照 N 那一局登记的，中间层拿不到
                log = nf.FlowLog(sc, kit.goals)
                r, full = nf.flow(sc, kit, root, t, init, log)
                more = {"memory": memory}
            if name in ("single", "calm", "moved"):
                more["placed"] = sc.scene.told
            if name != "off":
                more["fixtures"] = "random" if fixtures is None else "demo"
            who = dict(info, **{**t, "batch": name}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=desc, pid=os.getpid(), seconds=round(time.time() - t0, 2))
            batch.save_once(out / t["file"], {**log.arrays(dict(who, **{a: b for a, b in r.items() if a not in t}, **more)), **full}, i)
            print(t["file"], flush=True)                            # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对要用的
# ======================================================================
def words():
    """另拼五样要的：{整句: 指令向量}、名字的向量。只读模型文件里存的，不建模型、不用显卡。"""
    import torch

    from cerebel.evaluation import handoff_design as hd
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    return {t: np.asarray(v) for t, v in zip(ck["instructions"], ck["instruction_embeddings"])}, {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def digests(seeds, device):
    """{种子: 刚设成这个种子的随机流的摘要}。"""
    import torch
    return {s: ft.rs.digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


def fresh_of(seeds, device=None):
    seeds = sorted({s + n * ft.SEED_STEP for s in seeds for n in range(5)})
    if device is not None:
        return digests(seeds, device)
    with get_context("spawn").Pool(1) as one:                       # 另起进程用显卡：这个进程后面还要 fork
        return one.apply(digests, (seeds, "cuda"))


def feeds_of(say, rec, b):
    import torch
    torch.set_num_threads(1)
    return ft.feeds(rec, b, {t: torch.from_numpy(v) for t, v in say[0].items()}, say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config(), ft.places())


def sourced(rec, x, plan):
    """来源：这个文件该是哪一局；提交、模型、种子、起点。"""
    m, k, e = rec["meta"], x.get("instr"), x.get("episode")
    want = {"batch": x["batch"], "file": x["file"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    if x["batch"] in ("calm", "moved"):
        want |= {"cell": x["cell"], "way": x["way"], "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": ad.SCENE[k], "layout": ad.THING if x["slide"] and x["slide"][2] == "start" else ad.HERE, "fixtures": "random", "start_desc": f"init_states[{e % ad.STARTS}]"}
    elif x["batch"] == "single":
        want |= {"way": "again", "slide": x["slide"], "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS}
    elif x["batch"] == "apart":
        want |= {"arm": "A", "instr": k, "episode": e, "start": e % ad.STARTS}
    return [f"{y} 不对" for y, v in want.items() if m.get(y, "没有") != v]


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


# ======================================================================
# 甲：和旧记录
# ======================================================================
def old_check(say, regions, fresh, plan, x):
    """甲的一局 → {n, owed, bad}。"""
    p, times = BASE / x["path"], next((t["times"] for t in plan["tasks"] if t["file"] == x["file"]), None) if x["batch"] == "off" else None
    owed = Counter({"甲 局": 1, "甲 P 的账": x["batch"] == "single", "甲 表外": x["batch"] == "apart", "局": 1, "点": 1, "空值": 1, "超过": 1, "报的事": x["batch"] == "off", "手": x["batch"] == "off", "随机流": x["batch"] == "off"})
    if not p.exists():
        return {"n": Counter(), "owed": owed, "bad": [("齐全", x["path"], "没有")]}
    rec, old = hs.load(p), hs.load(x["old"])
    bad = sourced(rec, x, plan)
    got = ft.one_old(rec, x, old, regions, ft.places(), times, fresh)
    n, bad = got["n"], [("齐全", x["path"], y) for y in bad] + [(r, x["path"], w) for r, w in got["bad"]]
    n["甲 局"] = n.pop("旧", 0)
    if got["b"] is not None:
        d, many = feeds_of(say, got["rec"], got["b"])
        bad += [(r, x["path"], w) for r, w in d]
        n.update({"采样": many, "甲 P 的账": x["batch"] == "single", "甲 表外": x["batch"] == "apart", "随机流": x["batch"] == "off", "随机流 次": many if x["batch"] == "off" else 0})
    owed.update(owed_of(rec))
    if x["batch"] == "off":
        owed["随机流 次"] += int(rec["sampled"].sum())
    return {"n": n, "owed": owed, "bad": bad}


def owed_of(rec):
    """按这份记录的逐步的列，该核几步、几次。"""
    T, mine, times = len(rec["action_cmd"]), int(np.isfinite(rec["action_policy"]).all(1).sum()), int(rec["sampled"].sum())
    return {"步": T, "策略发的步": mine, "停住移位的步": T - mine, "点 步": T, "空值 行": T - mine, "采样": times, "历史": times, "叫": times}


def first_look(name, say=None, fresh=None, regions=None, n_jobs=14):
    """甲的一批：登记的核对第 1、2、3、7 条都在里面，每次都重新核，不存结论；只印是哪一条、几局 → 全过没有。"""
    X = [x for x in ft.registered_first() if x["batch"] == name]
    plan, regions = load_json(BASE / name / "plan.json"), regions or load_json(REGIONS_PATH)["instructions"]
    fresh = fresh or fresh_of([t["seed"] for t in plan["tasks"]]) if name == "off" else fresh or {}
    with Pool(n_jobs) as pool:
        got = pool.map(partial(old_check, say or words(), regions, fresh, plan), X, chunksize=4)
    bad, n, owed = [b for g in got for b in g["bad"]], sum((g["n"] for g in got), Counter()), sum((g["owed"] for g in got), Counter())
    short = [f"{ft_counts(c)} 应核 {owed[c]:,}，核了 {n[c]:,}" for c in owed if owed[c] != n[c]]
    line6 = [g for x, g in zip(X, got) if name == "single" and (x["slide"], x["instr"], x["episode"]) == (ad.THING, 7, 6)]
    print(f"{ {'off': '关着重放旧入口', 'single': '开着，单条，和 P', 'apart': '开着，不在表里的'}[name]}：{len(X)} 局、{n['步']:,} 步（策略发的 {n['策略发的步']:,}，不是的 {n['停住移位的步']:,}），和旧记录逐位相同的 {sum(not g['bad'] for g in got)} 局，有问题的 {len({p for _, p, _ in bad})} 局 {[f'［{r}］{p} {w}' for r, p, w in bad[:4]] or ''}{'；少核了：' + '；'.join(short) if short else ''}" + (f"；006 号（去抓 #7）{'相同' if line6 and not line6[0]['bad'] else '不同'}" if line6 else ""), flush=True)
    return not bad and not short and len(X) > 0


ft_counts = lambda c: COUNTS.get(c, c)


# ======================================================================
# 乙：一对两支
# ======================================================================
def check_pair(plans, say, regions, fresh, num, pair):
    """同一格、同一个编号的两支：读记录、核来源，照 inflow_stats 核到底，和旧记录比前段，两支互相比，再数成一行。遇到不过的接着核。"""
    n, owed, bad, arms, recs, far = Counter(), Counter(), [], {}, {}, []
    for x in pair:
        p = BASE / x["path"]
        peer = ft.partner(x)
        owed.update({"局": 1, "点": 1, "空值": 1, "超过": 1, "报的事": 1, "手": 1, "滑": 1, "随机流": 1, "摆场景": 1, "前段": peer is not None, "旧": peer is not None})
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        rec = recs[x["way"]] = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["batch"]])]
        vec = None
        if x["slide"]:
            other = meta_of(ft.source(x))
            vec = other["placed"]["offset"]
            who, k, *_ = x["slide"]
            bad += [("旧记录配没配对", x["path"], "向量不是该配的那一局的")] * ((other["layout"], other["way"], other["instr"], other["episode"], other["seed"]) != (who, "walk", k, x["episode"], ad.SEED + ad.STEP * k + x["episode"]))
        got = ft.one(rec, x, vec, regions, ft.places(), num, fresh)
        n.update(got["n"])
        bad += [(r, x["path"], y) for r, y in got["bad"]]
        owed.update(owed_of(rec) | {"平移": int(rec["follow_slide"].sum()), "随机流 次": int(rec["sampled"].sum()), "开账": sum(d["what"] == "open" for d in rec["meta"]["diary"] or ())})
        if got["b"] is None:
            continue
        d, many = feeds_of(say, rec, got["b"])
        n["采样"] += many
        bad += [(r, x["path"], y) for r, y in d]
        if peer is not None:
            old = hs.load(peer)
            n["旧"] += 1
            bad += [(r, x["path"], y) for r, y in ft.matched(old, x)]
            d, c, cut = ft.front(rec, old, x, got["x"], got["b"])
            bad += [(r, x["path"], y) for r, y in d]
            n.update({"前段": 1, "前段 步": c})
            owed["前段 步"] += c
            far.append([x["batch"], x["cell"], x["way"], c, cut])
        arms[x["way"]] = ft.arm(rec, x, got["x"], got["b"])
    owed["两支"] = 1
    if len(recs) == 2:
        bad += [(r, pair[0]["path"], y) for r, y in ft.twins(recs[ft.OFF], recs[ft.ON])]
        n["两支"] += 1
    return {"n": n, "owed": owed, "bad": bad, "row": ft.row_of(pair[0], arms) if len(arms) == 2 else None, "far": far}


def recount(extra=()):
    """另写的脚本从原始记录重算 → ({数, 支, 命令差} 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(ELSE), str(BASE), *extra], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本半小时没有跑完"
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def same_value(x, y):
    """浮点数差不到 1e-9 算一样；整数、步号、过没过、说法要完全一样。分数是 [分子, 分母]，两个整数，一个都不许差。"""
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same_value, x, y))
    if type(x) is float and type(y) is float:
        return abs(x - y) < 1e-9
    return type(x) is type(y) and x == y


def differ(R, rows, other):
    """报表的数、逐局的每一项，和另写的比 → (数里不同的, 逐局里不同的, 几个数, 几支)。"""
    a, b = ft.numbers(R), other["数"]
    nums = [k for k in sorted({*a, *b}) if k not in a or k not in b or not same_value(a[k], b[k])]
    A, B, each = wt.tame(ft.steps_of(rows)), other["支"], []
    for z in sorted({*A, *B}):
        if z not in A or z not in B:
            each.append(f"{z}：有没有这一支")
            continue
        each += [f"{z}：{ft.KEY_SAY[c]}" for c, p, q in zip(ft.KEYS, A[z], B[z]) if not same_value(p, q)] + ["长度"] * (len(A[z]) != len(B[z]))
    return nums, each, len(b), len(B)


def cost(name, steps):
    q = [json.loads(x) for x in (BASE / name / "queue.jsonl").read_text().splitlines()]
    return [name, f"{len(load_json(BASE / name / 'plan.json')['tasks']):,}", f"{steps:,}", max(x["jobs"] for x in q), f"{sum(x['wall'] for x in q):.0f}", f"{sum(p.stat().st_size for p in (BASE / name).rglob('*')) / 1e6:.0f}"]


def refuse(items, bad):
    print("\n".join(item_table(items)), *(["有问题的（前 12 条）："] + [f"- {x}" for x in bad[:12]] if bad else []), "", "核对没有全过：停。没有写报表", sep="\n")
    return False


COUNTS = {"甲 局": "甲：和旧记录共有的列、记的事逐位相同（局）", "甲 P 的账": "甲 single：P 的账和这次的相同（局）", "甲 表外": "甲 apart：没有一步多加，喂的是真的（局）", "局": "账、实发的，逐列另推（局）", "步": "账、实发的（步）", "策略发的步": "其中策略发的（步）", "停住移位的步": "停住、等着、停满、抬手、移位的命令照公式另算（步）", "报的事": "报的事、回的话照规矩另推（局）", "手": "手的状态、停、移位的相另推（局）",
          "开账": "开着的那支开账（次）", "采样": "喂的五样，从真的状态另拼（次采样）", "历史": "真的历史（次采样）", "叫": "叫模型以前、以后，真的历史和当前状态（次采样）", "滑": "该滑哪几步、为什么停另推（局）", "平移": "平移前后的整份状态（次）", "点": "控制器用的那个点（局）", "点 步": "控制器用的那个点（步）", "空值": "空值只在该在的行（局）", "空值 行": "整行空值（行）", "超过": "策略原来的有没有超过 ±1（局）", "随机流": "每一句第一次采样的随机流（局）", "随机流 次": "随机流往前走（次采样）",
          "摆场景": "开局怎么摆的（局）", "两支": "两支之间，开局、种子、向量（对）", "旧": "前段用的旧记录是不是该配的那一局（局）", "前段": "和 J、N 同编号逐位比前段（局）", "前段 步": "和 J、N 比前段（步）", "逐局": "另写的脚本，逐局比（支）"}
FRONT = ("off", "single", "apart")
ITEMS = (                                                           # (核对表里一行, 收哪几条的问题, 核了多少看哪几样)
    ("2. 甲三批：和旧记录同编号共有的列、记的事逐位相同，原来交还的局、空值的行也在内（off、single、apart）", ("和旧记录逐位相同",), ("甲 局",)), ("2. 甲 single：P 自己的账那几列和这次的 follow_ 逐位相同", ("P 的账和这次的相同",), ("甲 P 的账",)), ("9. 不在表里的：没有一步多加，喂的是真的（apart；乙里打开炉子那句归第 6 条）", ("不在表里的也修",), ("甲 表外",)),
    ("5. 每一步是谁发的，用的是第几口的第几个，扔掉的是哪几个，每一句的几个记号，都从整口动作、状态、说的话正着推（五批；single、apart 全是策略发的）", ("谁发的",), ("局", "步", "策略发的步")), ("6、8. 账另推：开账、每步多加多少、B、S、w、减数、门、认、补量，和关着的没有账（五批）", ("账",), ("局", "开账")), ("6. 实发的、策略原来的、旧的那一列，逐位相同（五批）", ("实发的",), ("步",)), ("6. 每一次采样喂的五样，和另拼的逐位相同（五批）", ("喂的五样",), ("采样",)), ("6. 真的历史、当前状态没有被改过：采样以前、喂的时候，叫模型以前、以后（五批）", ("真的历史、当前状态",), ("历史", "叫")),
    ("7. 停住、等着、停满、抬手、移位的命令，照公式另算，逐位相同（off、calm、moved）", ("停住、移位的命令",), ("停住移位的步",)), ("7. 不是策略发的步，一点没加（calm、moved）", ("停着的步还在加",), ("停住移位的步",)),
    ("10. 滑得对：该滑哪几步、为什么停另推；每次平移，以前那份 = 上一步做完的，以后那份 = 照次序加上这一段、速度清零，别的一个没动（calm、moved）", ("滑",), ("滑", "平移")), ("4、10. 停在哪一步、什么时候说、怎么收尾，照剧本另推（off、calm、moved）", ("停和滑", "收尾"), ("报的事",)), ("11. 报的事，次序和原因，照新入口的规矩另推（off、calm、moved）", ("报的事",), ("报的事",)), ("11. 回的话，同上（off、calm、moved）", ("回的话",), ("报的事",)), ("手的状态、停的第几步、移位的相，另推（off、calm、moved）", ("手和停住",), ("手",)),
    ("3. 和 J 的现在、N 的边走边对同编号逐位比到停住、按停那一步，或者自己认的前一步（calm、moved 里有得比的格）", ("和旧记录的前段", "旧记录配没配对"), ("前段", "前段 步", "旧")), ("4. 两支之间：开局的状态、种子、起点、摆的、向量相同（calm、moved）", ("两支之间",), ("两支",)), ("开局怎么摆的：没挪的平移 0，挪了的和 N 的向量一样（calm、moved）", ("摆场景",), ("摆场景",)), ("随机流：每一句第一次采样是这个种子的，以后每一次都往前走了（off、calm、moved）", ("随机流",), ("随机流", "随机流 次")),
    ("单 7. 控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前那个点，每一步每一轴差不到 1e-9 毫米，停住、移位、滑的步也算（五批）", ("控制器的点",), ("点", "点 步")), ("单 7. 空值只在另推出来不是策略发的那些行，整行；别的数全部有限（五批）", ("空值",), ("空值", "空值 行")), ("单 7. 策略原来的命令没有一步超过 ±1（五批）", ("策略原来的超过 ±1",), ("超过",)), ("别的：每一列的长度（五批）", ("长度",), ("局",)))
FULL = "12. 齐全：照登记的清单，每个文件一个不多一个不少；五批同一个提交，没有未提交的改动；模型、种子、起点"
EACH, NUMBERS, FAR_CMD = "12. 另写的脚本逐局比：每一支的每一项", "12. 另写的脚本从原始记录重算报表里的每一个数，判据的两端是精确分数", "另写的脚本：停住、移位的命令照公式另算，差不到 1e-9"
WHOLE_, GOLD, OLDS = "12. 每一条都核全了，一局不少，应该核到的没有一样是 0；对数对", "1. golden 10 组不变", "1. 旧记录照五份封存清单没有变，用以前、用完以后各核一遍"


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True, regions=None, device=None):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、{'、'.join(nd.BATCHES)}）；对照是 {ft.ENTRY}、{ft.P}、{ft.FEEL}、{ft.J}、{ft.N}"
    print(where, flush=True)
    before, many_sealed = sealed()
    first, second, bad, plans = ft.registered_first(), ft.registered(), [], {}
    X, say, regions, num = first + second, say or words(), regions or load_json(REGIONS_PATH)["instructions"], ft.rules()
    text = ft.DOC.read_bytes()
    if hashlib.sha256(text[text.index("# 接进流程（简称 R）".encode()):][:nd.DESIGN_BYTES]).hexdigest() != nd.DESIGN_SHA256:
        bad.append(("齐全", "in_flow.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in nd.BATCHES:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in X if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "几批", "不在同一个提交上"))
    fresh = fresh_of([ad.SEED + ad.STEP * x["instr"] + x["episode"] for x in second] + [t["seed"] for t in plans["off"]["tasks"]], device)
    pairs = {}
    for x in second:
        pairs.setdefault((x["batch"], x["cell"], x["episode"]), []).append(x)
    n, owed, steps, res, one = Counter(), Counter({"逐局": len(second)}), Counter(), [], []
    with Pool(n_jobs) as pool:
        for name in nd.FIRST:
            got = pool.map(partial(old_check, say, regions, fresh, plans[name]), [x for x in first if x["batch"] == name], chunksize=4)
            one += got
            steps[name] = sum(g["n"]["步"] for g in got)
        res = pool.map(partial(check_pair, plans, say, regions, fresh, num), pairs.values(), chunksize=4)
    for r in one + res:
        bad += r["bad"]
        n.update(r["n"])
        owed.update(r["owed"])
    for key, r in zip(pairs, res):
        steps[key[0]] += r["n"]["步"]
    gold, about = golden()
    rows = [r["row"] for r in res]
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    R, nums, each, told, fits, gap = None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0, True, None
    if all(rows):
        R = ft.report(rows)
        other, x = recount(extra)
        nums, each = [x], [x]
        if other:
            nums, each, told, n["逐局"] = differ(R, rows, other)
            gap = other["命令差"]
        fits = bool(ft.SCALE) or all(R["tests"][i]["n"] == v for i, v in ft.PAIRS.items())
    after, _ = sealed()
    short = [f"{t}：应核 {owed[c]:,}，核了 {n[c]:,}" for c, t in COUNTS.items() if owed[c] != n[c]] + [f"{COUNTS[c]}：一样都没有核到" for c in {c for *_, cs in ITEMS for c in cs} if not n[c]]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", COUNTS[c]).group(1)
    items = [(FULL, not by["齐全"], f"{len(X):,} 局，提交 {plans['off']['commit'][:7]}，问题 {by['齐全']}")]
    items += [(t, not any(by[r] for r in rules), "，".join(f"{n[c]:,} {unit(c)}" for c in counts) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 支，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), (FAR_CMD, gap is not None and gap < 1e-9, "没有算" if gap is None else f"最多差 {gap:.1e}"), (WHOLE_, not short and fits, f"{len(COUNTS)} 样，少了的 {len(short)}；对数{'对' if fits else '不对'}"), (GOLD, gold, about), (OLDS, not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in nd.BATCHES], [[t, f"{owed[c]:,}", f"{n[c]:,}"] for c, t in COUNTS.items()]
    far = far_table([f for r in res for f in r["far"]])
    commit, rare = plans["off"]["commit"], branches(rows)
    text = ["# 接进流程（R）", "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。五批、合成检查、核对、报表都在提交 {commit[:7]} 上（报表在 {batch.head()[:7]}）。", "", "## 核对（设计第 6 节、单子三；第 13、14 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "和旧记录比前段，每一格：", "", *far, "实际遇到几局的分支（没遇到的由合成检查盖住）：", "", *hs.table(["分支", "几局"], rare), *ft.lines(R), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["ok"], "commit": commit, "report_commit": batch.head(), "where": where, "items": plain_(items), "counts": full, "front": far, "rare": rare, "report": R, "predictions": ft.predictions(R), "read": ft.reading(R), "rows": rows}
    if save:
        out = BASE / REPORT
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


def far_table(F):
    """前段：每一格两支各比了几局、几步，提前截断的几局。"""
    out = {}
    for b, c, w, s, cut in F:
        v = out.setdefault((b, c, w), [0, 0, 0])
        v[0], v[1], v[2] = v[0] + 1, v[1] + s, v[2] + cut
    return hs.table(["格", "支", "和谁比", "几局", "几步", "自己先认过、提前截断的"], [[ft.TITLE[f"{b} {c}"], {"on": "开", "off": "关"}[w], "N 的边走边对" if w == "on" else "J 的现在", n, f"{s:,}", cut] for (b, c, w), (n, s, cut) in out.items()])


def branches(rows):
    """少见的分支各遇到几局。"""
    A = [(r, w, a) for r in rows for w, a in r["arms"].items()]
    return [["开头出界，当没偏", sum(bool(a["out"]) for *_, a in A)], ["继续时补量", sum(bool(a["mends"]) for *_, a in A)], *([f"没按停：{k}", sum(a["halted"] == k for *_, a in A)] for k in ft.HALTED[1:]), ["同一步里既补过、又照旧认了", sum(a["both"] for *_, a in A)], ["停以前就合了、张了", sum(bool(a["before"]) for *_, a in A)],
            ["被拒", sum(a["kind"] == "被拒" for *_, a in A)], ["放好以后没退开", sum(a["stuck"] for *_, a in A)], ["到了 980 步", sum(a["kind"] == "步数满" or a["steps"] == nd.MOST for *_, a in A)]]


# ======================================================================
# 假批次
# ======================================================================
SMALL = {200: 10, 100: 10, 30: 4, 20: 3, 10: 3, 5: 1}               # 故意弄错时用缩小的规模：每格 10 个编号，5 个起点，重抽 300 次
INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_old(job):
    """一份旧记录：N、J、P、gen2_feel 的，或者旧入口的，都由旧的接线造。"""
    from cerebel.evaluation import inflow_synth as syn
    path, kind, t = job
    if kind == "entry":
        g, k, e = t
        times, seed = syn.clock({"run": "run", "stop": "stop", "swap": ("swap", "card")[e % 2]}[g], 10 * k + e)
        save(path, syn.play_entry(times, 10 * k + e, seed), file=f"{g}/{Path(path).name}", batch="replay", group=g, episode=10 * k + e)
    elif kind == "p":
        save(path, syn.play_p(t, t["slide"] and syn.vector(t["slide"], t["instr"], t["episode"])))
    else:
        save(path, syn.play_feel(t) if kind == "feel" else syn.play_n(t))


def fake_new(job):
    from cerebel.evaluation import inflow_synth as syn
    path, x, more, kw = job
    if x["batch"] == "off":
        old = meta_of(x["old"])
        rec = syn.play_off(old["times"], old["episode"], old["seed"], **kw)
        more = {**more, "file": x["file"], "group": old["group"], "episode": old["episode"]}
    elif x["batch"] == "single":
        t = next(t for name in ("still", "main") for t in nd.gd.tasks(name) if t["file"] == x["file"])
        rec = syn.play_single(t, t["slide"] and syn.vector(t["slide"], t["instr"], t["episode"]), **kw)
    elif x["batch"] == "apart":
        rec = syn.play_apart(next(t for t in syn.FEEL() if t["file"] == x["file"]), **kw)
    else:
        rec = syn.play(syn.task_of(x), x["slide"] and syn.vector(x["slide"][0], x["slide"][1], x["episode"]), **kw)
        more = {**more, "fixtures": "random", "start_desc": f"init_states[{x['episode'] % ad.STARTS}]"}
    save(path, rec, **INFO, **more)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：旧记录，封存 → 五批 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import inflow_synth as syn
    keep, root, said, me = BASE, Path(root), io.StringIO(), sys.modules[__name__]
    dirs = {"N": root / "N", "J": root / "J", "P": root / "P", "ENTRY": root / "entry", "FEEL": root / "feel"}
    patch = [mock.patch.object(ad, "STARTS", 5 if small else ad.STARTS), mock.patch.object(ft, "DRAWS", 300 if small else ft.DRAWS), mock.patch.object(ft, "SCALE", SMALL if small else {}), *(mock.patch.object(ft, k, str(v)) for k, v in dirs.items())]
    size = lambda n: SMALL[n] if small else n
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "R"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            (root / "regions.json").write_text(json.dumps({"instructions": syn.REGIONS}))
            say = ({t: v for t, v in syn.VEC.items()}, None)
            olds = {f"{dirs['ENTRY']}/{g}/{k}_ep{e:03d}.npz": ("entry", (g, k, e)) for g in ("run", "stop", "swap") for k in (1, 5, 9) for e in range(size(30) // 3 + (small and k == 1))}
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.map(fake_old, [(p, *v) for p, v in olds.items()], chunksize=1)
                first, second = ft.registered_first(), ft.registered()
                more = {x["old"]: ("p", next(t for name in ("still", "main") for t in nd.gd.tasks(name) if t["file"] == x["file"])) for x in first if x["batch"] == "single"} | {x["old"]: ("feel", next(t for t in syn.FEEL() if t["file"] == x["file"])) for x in first if x["batch"] == "apart"}
                for x in second:
                    for p in {ft.partner(x), x["slide"] and ft.source(x)} - {None}:
                        a, way, k = re.search(r"/(here|thing|goal)_(now|walk)_i(\d+)_", p).groups()
                        more[p] = "n", syn.n_task(a, way, int(k), x["episode"])
                pool.map(fake_old, [(p, *v) for p, v in more.items()], chunksize=4)
                seals = {}
                for name, d in dirs.items():
                    mine = sorted(str(p) for p in d.rglob("*.npz"))
                    own = root / f"{name}.sha256"
                    own.write_text("".join(f"{digest_of(p)}  {p}\n" for p in mine))
                    seals[str(own)] = (len(mine), digest_of(own))
                stack.enter_context(mock.patch.object(me, "SEALS", seals))
                for name in nd.BATCHES:
                    mine = [x for x in first + second if x["batch"] == name]
                    pool.map(fake_new, [(BASE / x["path"], x, {"git_commit": batch.head(), "batch": name}, {}) for x in mine], chunksize=4)
                    task = lambda x, name=name: {"file": x["file"]} | ({"seed": m["seed"], "times": m["times"]} if name == "off" and (m := meta_of(x["old"])) else {})
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [task(x) for x in mine], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(mine)}))
                fresh = fresh_of([t["seed"] for t in load_json(BASE / "off/plan.json")["tasks"]], "cpu")
                same = all([first_look(x, say, fresh, syn.REGIONS) for x in nd.FIRST])
            quiet = said.getvalue()
            extra = ["--regions", str(root / "regions.json"), "--calm", str(size(200)), "--moved", str(size(100)), "--starts", str(ad.STARTS), "--draws", str(ft.DRAWS)]
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, regions=syn.REGIONS, device="cpu", **kw)
            caught = spoils(ok, first + second) if spoil else {}    # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / REPORT / "report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 七条主判", "## 第六条，单独算", "## 每一格", "## 三种数法并排", "## 没做成的停在哪一步", "## 各句做成多少，整串走完多少", "## 滑了多少", "## 开着的那支：补量和认", "## 移位", "## 碰倒别的，路上碰着什么", "## 预测", "## 照第 7 节怎么读", "## 开销", "和旧记录比前段，每一格", "实际遇到几局的分支")
            fine = same and went and all(x in text for x in heads) and len(went["predictions"]) == 14 and "做成" not in quiet and "None" not in text and "nan" not in text.lower() and all(good for _, good, _ in went["items"])
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS, FAR_CMD)) + "；跑批、甲逐局核的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '没有')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok, X):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import inflow_synth as syn
    got, me = {}, sys.modules[__name__]
    head = lambda s: next(t for t in (*(t for t, *_ in ITEMS), FULL, EACH, NUMBERS, FAR_CMD, WHOLE_, OLDS) if s in t)[:14]
    full, olds, each, nums, count, front, first_, slid, book, sent, fed, start, twin, point, null, source = map(head, ("12. 齐全", "照五份封存清单没有变", "脚本逐局比", "报表里的每一个数", "每一条都核全了", "同编号逐位比到停住", "2. 甲三批", "滑得对", "账另推", "实发的、策略原来的", "喂的五样", "每一句第一次采样", "两支之间", "第一个小拍以前那个点", "空值只在另推", "同编号逐位比到停住"))
    find = lambda b, **kw: next(x for x in X if x["batch"] == b and all(x.get(k) == v for k, v in kw.items()))
    A, B, C = find("moved", cell="near_1", way="on", episode=3), find("calm", cell="swap_9", way="on", episode=0), find("calm", cell="wait_1", way="off", episode=1)
    S, F, O = find("single", slide="thing", instr=7, episode=0), find("apart", instr=6), find("off", group="stop")
    a, b, c, s, f, o = (BASE / x["path"] for x in (A, B, C, S, F, O))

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

    def record(p, g):
        def change():
            rec = hs.load(p)
            g(rec)
            save(p, rec)
        return [p], change

    def rewrite(p, g):
        def change():
            x = load_json(p)
            g(x)
            p.write_text(json.dumps(x))
        return [p], change

    def anew(x, **kw):
        """这一局重跑一遍，跑的时候就弄错。"""
        return [BASE / x["path"]], lambda: fake_new((BASE / x["path"], x, {"git_commit": batch.head(), "batch": x["batch"]}, kw))
    nudge, meta = syn.nudge, syn.meta
    # 清单、来源、旧记录
    attempt("少一个回合", [a], a.unlink, by=full)
    attempt("清单少一局，文件也少", [BASE / "moved/plan.json", a], lambda: (a.unlink(), rewrite(BASE / "moved/plan.json", lambda x: x.update(tasks=[t for t in x["tasks"] if t["file"] != A["file"]]))[1]()), by=full)
    ghost = BASE / "moved/steps/near_1_on_ep900.npz"
    attempt("多跑了一局", [BASE / "moved/plan.json"], lambda: (save(ghost, hs.load(a)), rewrite(BASE / "moved/plan.json", lambda x: x["tasks"].append({"file": f"steps/{ghost.name}"}))[1]()), by=full, made=[ghost])
    attempt("没有提交干净", *record(a, meta(lambda m: m.update(git_dirty=True))), by=full)
    attempt("几批不在同一个提交上", *rewrite(BASE / "moved/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("种子差一个", *record(b, meta(lambda m: m.update(seed=m["seed"] + 1))), by=full)
    attempt("两支的文件换了", [a, a.with_name(a.name.replace("_on_", "_off_"))], lambda: (lambda p, q, x, y: (p.write_bytes(y), q.write_bytes(x)))(a, a.with_name(a.name.replace("_on_", "_off_")), a.read_bytes(), a.with_name(a.name.replace("_on_", "_off_")).read_bytes()), by=full)
    for what, p in (("旧入口的", O["old"]), ("P 的", S["old"]), ("gen2_feel 的", F["old"]), ("J 的", ft.partner(C)), ("N 的向量", ft.source(A))):
        attempt(f"旧记录变了一个文件，{what}", *record(p, meta(lambda m: m.update(别的=1))), by=olds)
    attempt("封存清单被换掉", [next(iter(SEALS))], lambda: Path(next(iter(SEALS))).write_text(Path(next(iter(SEALS))).read_text() + "\n"), by=olds)
    # 配对
    few, partner, vector_at = SMALL[100], ft.partner, ft.source
    attempt("对照配错了编号", patch=lambda: mock.patch.object(ft, "partner", lambda x: partner(dict(x, episode=(x["episode"] + 1) % few))), by=source)
    attempt("对照配错了编号，核来源的也没看出来", patch=lambda: _both(mock.patch.object(ft, "partner", lambda x: partner(dict(x, episode=(x["episode"] + 1) % few))), mock.patch.object(ft, "matched", lambda *z: [])), by=front)
    attempt("向量拿了别的编号的", patch=lambda: mock.patch.object(ft, "source", lambda x: vector_at(dict(x, episode=(x["episode"] + 1) % few))), by=source)
    attempt("100 个和 200 个混了：没挪的多核了、挪了的少核了", patch=lambda: mock.patch.object(ft, "SCALE", {**SMALL, 200: SMALL[200] - 1}), by=full)
    # 跑的时候就弄错
    for what, x, name, by in (("继续时没补量", A, "继续时没补量", book), ("补量只换了一帧", A, "补量只换了一帧", fed), ("一支的滑错了一步", A, "一支的滑错了一步", slid), ("关着也走了新代码", find("moved", cell="start_9", way="off", episode=0), "关着也走了新代码", book)):
        file, pairs, *_ = syn.MUTANTS[name]
        attempt(what, *anew(x, how=syn.broken(file, *pairs)), by=by)
    # 记录里弄错的，在整批里也要停下
    for what, p, g, by in (("甲：single 的状态差末位", s, nudge("state_eef_quat", (3, 1)), first_), ("甲：apart 的状态差末位", f, nudge("flat", (-1, 4)), first_), ("甲：off 的状态差末位", o, nudge("state_eef_pos", (-1, 0)), first_), ("甲：off 的空值行少了一格", o, lambda r: r["action_policy"].__setitem__((int(np.flatnonzero(r["follow_who"])[0]), 3), 0.0), null), ("账差末位", a, nudge("follow_S", (30, 1)), book), ("实发的差末位", b, syn.put("action_cmd", 0, 0), sent), ("平移以后差末位", a, nudge("follow_slide_after", (3, 10)), slid), ("控制器的点差 2e-9 毫米", c, nudge("follow_point", (7, 1), lambda v: v + 2e-12), point), ("喂的差末位", b, nudge("follow_things", (2, 1, 0, 0)), fed),
                           ("前段差末位", c, nudge("state_obj_pos", (3, 2, 0)), front), ("后来有一次采样的随机流不同", b, meta(lambda m: m["samples"][-1].update(noise=m["samples"][-2]["noise"])), start), ("两支的开局不同", b, nudge("state_obj_quat", (0, 1, 0)), twin)):
        attempt(what, *record(p, g), by=by)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (nudge("follow_B", (3, 0))(r), r["meta"]["feeds"][-1].update(proprio="x"))), by=fed)
    # 少核了
    one_, feeds_ = ft.one, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(ft, "one", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x["cell"] == "held_9" else y)(one_(rec, x, *z))), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, b: ([], 0) if rec["meta"].get("cell") == "far_2" else feeds_(say, rec, b)), by=count)
    # 数法：核对记录看不出来，靠另写的脚本
    arm_ = ft.arm

    def mine(key, how, when=lambda rec, line: line["cell"] == "swap_9"):
        def g(rec, line, x, b):
            y = arm_(rec, line, x, b)
            if when(rec, line):
                y[key] = how(y, rec, line, x)
            return y
        return lambda: mock.patch.object(ft, "arm", g)
    attempt("用“曾经成立”当了做成", patch=mine("won", lambda y, *_: y["ever"], lambda *_: True), by=each)
    attempt("换的那格数了放到炉子那句", patch=mine("won", lambda y, rec, line, x: any(e["kind"] == "done" and e["instruction"] == ft.STOVE for e in x.events)), by=each)
    attempt("接的两格只看后一句的末帧", patch=mine("last", lambda y, rec, line, x: bool(rec["follow_pred"][-1, ft.PREDS.index(ft.WHOLE[line["say"][1]])]) or not y["last"], lambda rec, line: line["cell"].startswith("chain")), by=each)
    attempt("碰倒漏扣了盘子", patch=lambda: mock.patch.object(ft, "knocked", lambda rec, free, real=ft.knocked: real(rec, tuple(o for o in free if o != ft.PLATE))), by=each)
    attempt("补完还欠多少取命令执行以后", patch=mine("mends", lambda y, *_: [[w, None if g is None else g + 0.5, h, m] for w, g, h, m in y["mends"]], lambda rec, line: line["cell"] == "near_1"), by=each)
    attempt("滑了几段多数一段", patch=mine("pieces", lambda y, *_: y["pieces"] + 1), by=each)
    attempt("停以前就合了没有看", patch=mine("before", lambda y, *_: None, lambda *_: True), by=each)
    attempt("重抽表用了 P 的种子", patch=lambda: mock.patch.object(ft, "SEED_DRAW", 20270703), by=nums)
    attempt("关减开，减反了", patch=lambda: mock.patch.object(ft, "pairs", lambda rows, cell, key, real=ft.pairs: [(s_, y, x) for s_, x, y in real(rows, cell, key)]), by=nums)
    attempt("格与格没有等权", patch=lambda: mock.patch.object(ft.wt, "spread", lambda cells, pick, real=wt.spread: real([(k, [v for _, g in cells for v in g]) for k in [cells[0][0]]] if len(cells) > 1 else cells, pick)), by=nums)
    attempt("第五条漏了一格", patch=lambda: mock.patch.dict(ft.GROUPS, {"五": ft.ALL[:-1]}), by=nums)
    attempt("第六条混进了前面", patch=lambda: mock.patch.dict(ft.GROUPS, {"四甲": ft.GROUPS["四甲"] + ft.GROUPS["六"]}), by=nums)
    attempt("判据判反了", patch=lambda: mock.patch.object(ft, "passes", lambda c, i, real=ft.passes: not real(c, i)), by=nums)
    attempt("停点少看一格", patch=lambda: mock.patch.object(ft, "STOP_LINE", 1000), by=nums)
    # 一局的一项、一个数差一点：另写的那边
    recount_ = recount

    def told(g):
        def h(*z):
            x, y = recount_(*z)
            g(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", h)
    line = f"moved near_1 on {A['episode']}"
    bump = lambda k, how: lambda x: x["支"][line].__setitem__(ft.KEYS.index(k), how(x["支"][line][ft.KEYS.index(k)]))
    attempt("重算里一局的步数差一", patch=told(bump("steps", lambda v: v + 1)), by=each)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=each)
    attempt("重算里第一条的下界，分子差 1", patch=told(lambda x: x["数"]["R tests 一 lo"].__setitem__(0, x["数"]["R tests 一 lo"][0] + 1)), by=nums)
    attempt("重算里一个中位数差 1e-6", patch=told(lambda x: x["数"].update({"R cells calm wait_1 on 移位 完了离多远": x["数"]["R cells calm wait_1 on 移位 完了离多远"] + 1e-6})), by=nums)
    attempt("重算里停住的命令差得多", patch=told(lambda x: x.update(命令差=1e-6)), by=FAR_CMD[:14])
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    return got


@contextlib.contextmanager
def _both(*patches):
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        yield


def synth():
    from cerebel.evaluation import follow_flow as ff
    from cerebel.evaluation import inflow_synth as syn
    batch.need_clean()
    items, old = syn.items(), ff.again()
    items.append(("表里的老地方、老高度，从 48 条示教重算", all(a < ff.NEAR_OLD and b < ff.NEAR_HIGH for v in old.values() for _, a, b in v), "；".join(f"#{k} " + "，".join(f"{o} 差 {a:.4f}、高 {b:.3f} 毫米" for o, a, b in v) for k, v in old.items())))
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# R：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain_(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=nd.OUT)
    parsers["run"].add_argument("batch", choices=nd.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=nd.BATCHES)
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
