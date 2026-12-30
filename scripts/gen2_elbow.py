"""看一眼肘（T）的运行入口。设计、判据、登记见 docs/gen2/elbow.md，跑批用的数在 evaluation/elbow_design.py；核对那边的清单从设计原文、登记里读（elbow_stats.registered）。

    python scripts/gen2_elbow.py synth          # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下
    python scripts/gen2_elbow.py run check      # 甲：和 S 的旧记录逐位比，157 局；有一个数不同就停
    python scripts/gen2_elbow.py run main       # 乙：六格四支，4,800 局；甲每次都从头重新核过才跑
    python scripts/gen2_elbow.py verify         # 从头核，出七条、岔口表和全部报表 → report/
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_elbow/<哪一次>，动手以前、登记、代码各录一次；run main 和 verify 都会核）

输出在 runs/gen2_elbow/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录只读，用以前、用完以后各照封存清单核一遍。两批在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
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
from cerebel.evaluation import elbow_design as ed
from cerebel.evaluation import elbow_stats as et
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.pause_design import SCENE as TASK_OF

BASE, SEALS = Path(ed.OUT), dict(ed.SEAL)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", [f"runs/refactor_golden/gen2_elbow/{x}" for x in ("before", "registered", "code")]
ELSE = Path(__file__).with_name("gen2_elbow_recount.py")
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
    """旧记录照封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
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
    if name == ed.MAIN:
        p = BASE / ed.CHECK / "plan.json"
        if not p.exists() or batch.missing(BASE / ed.CHECK, load_json(p)["tasks"]):
            raise SystemExit("甲还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit("两批要在同一个提交上跑：现在的提交和甲的不同")
    bad, n = sealed()
    print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    if bad:
        raise SystemExit("旧记录变了")
    if name == ed.MAIN:
        if not first_look():
            raise SystemExit("甲没有核过：乙一局都不跑")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录齐，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": ed.DESIGN_SHA256, "tasks": ed.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name == ed.MAIN or first_look())


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import elbow as eb
    from cerebel.evaluation.entry_rig import CARDS, UPPER, teach
    from cerebel.evaluation.memory_run import sha
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    scene, at = None, None
    with tempfile.TemporaryDirectory() as d:
        root = teach(d)                                             # 每个进程现造一份口令和卡片，内容记进每个记录
        memory = {"upper": sha(root / UPPER), **{p.stem: sha(p) for p in sorted((root / CARDS).glob("*.json"))}}
        for t in todo:
            t0, k = time.time(), t["instr"]
            if specs[k]["task_id"] != t["scene"]:
                raise SystemExit("指令与编号、场景对不上")
            if at != t["scene"]:
                if scene is not None:
                    scene.close()
                scene, at = LiberoGoalScene(t["scene"], substeps=True), t["scene"]
            if len(scene.init_states) != ad.STARTS:
                raise SystemExit(f"{t['file']} 有 {len(scene.init_states)} 个起点，应为 {ad.STARTS}")
            sc = eb.place(scene, t, specs[k]["goal"])
            log = eb.ElbowLog(sc, kit.goals)
            r, full = eb.flow(sc, kit, root, t, scene.init_states[t["start"]], log)
            who = dict(info, **{**t, "batch": name}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), seconds=round(time.time() - t0, 2))
            batch.save_once(out / t["file"], {**log.arrays(dict(who, **{a: b for a, b in r.items() if a not in t}, memory=memory, placed=sc.scene.told, fixtures="random")), **full}, i)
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
    return {s: et.RULES.rs.digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


class Fresh(dict):
    """不在清单里的种子：没有摘要，比的时候算不同，不报错。"""

    def __missing__(self, seed):
        return None


def fresh_of(X, device=None):
    seeds = sorted({x["seed"] + n * et.RULES.SEED_STEP for x in X for n in range(5)})
    if device is not None:
        return Fresh(digests(seeds, device))
    with get_context("spawn").Pool(1) as one:                       # 另起进程用显卡：这个进程后面还要 fork
        return Fresh(one.apply(digests, (seeds, "cuda")))


def feeds_of(say, rec, b):
    import torch
    torch.set_num_threads(1)
    return et.RULES.feeds(rec, b, {t: torch.from_numpy(v) for t, v in say[0].items()}, say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config(), et.RULES.places())


def sourced(rec, x, plan, num):
    """来源：这个文件该是哪一局；提交、模型、种子、起点、这一支的数。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"batch": x["batch"], "file": x["file"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "cell": x["cell"], "way": x["way"], "instr": k, "episode": e,
            "seed": x["seed"], "start": e % ad.STARTS, "scene": TASK_OF[k], "layout": ad.HERE, "fixtures": "random", "start_desc": f"init_states[{e % ad.STARTS}]", "limit": num.script["most"]}
    y, eye = num.ways[x["way"]], num.eyes[x["way"]]
    want["away"] = {"up": y.up, "to": y.to, "least": y.least, "near": y.near, "wide": y.wide, "open_steps": y.let, "steps": y.most}
    want["look"] = {"at": eye.at, "need": eye.need, "readable": eye.readable}
    return [f"{y} 不对" for y, v in want.items() if m.get(y, "没有") != v]


def golden_same():
    """golden 每一次的 10 组都和 ref 逐步比 → (相同没有, 说明)。"""
    lack = [g for g in GOLDENS if not Path(g).exists()]
    if lack:
        return False, f"还没有录：{'、'.join(Path(g).name for g in lack)}"
    good, steps = 0, 0
    for g in GOLDENS:
        p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), GOLDEN, g], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
        same = sum(x.startswith("相同") for x in p.stdout.splitlines())
        good, steps = good + (p.returncode == 0 and same == 10), steps + sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return good == len(GOLDENS), f"{'、'.join(Path(g).name for g in GOLDENS)} {good} 次各 10 组相同，一共 {steps:,} 步"


# ======================================================================
# 一组：同一格、同一个编号的几支
# ======================================================================
def owed_of(rec):
    """按这份记录的逐步的列，该核几步、几次。"""
    T, mine, times = len(rec["action_cmd"]), int(np.isfinite(rec["action_policy"]).all(1).sum()), int(rec["sampled"].sum())
    return {"步": T, "策略发的步": mine, "停住移位的步": T - mine, "点 步": T, "空值 行": T - mine, "采样": times, "历史": times, "叫": times, "随机流 次": times, "松手 步": int((rec["leave_phase"] == 1).sum()), "往上 步": int((rec["leave_phase"] == 2).sum()), "老四段 步": int((rec["phase"] >= 0).sum()), "移位 次": len(rec["meta"]["moves"]), "离开 次": sum(v["left"] for v in rec["meta"]["moves"]), "余量 行": T + 1, "读数 步": T, "看了 次": sum(bool(v.get("glance")) for v in rec["meta"]["moves"])}


def check_group(plans, say, regions, fresh, num, group):
    """同一格、同一个编号的几支：读记录、核来源，照 elbow_stats 核到底；甲和旧记录比，乙几支之间比，再数成一行、一个岔口。遇到不过的接着核。"""
    n, owed, bad, got, kinds = Counter(), Counter(), [], {}, {}
    first = group[0]["batch"] == ed.CHECK
    for x in group:
        p, w = BASE / x["path"], x["way"]
        owed.update({"局": 1, "点": 1, "空值": 1, "超过": 1, "报的事": 1, "手": 1, "随机流": 1, "摆场景": 1, "甲 和旧记录": first, "几支 开头": not first and w != et.NOW, "几支 选择": not first and w != et.NOW, "看一眼 归类": not first and w == et.LOOK, "岔口 归类": not first and w == et.EARLY})
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        rec = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["batch"]], num)]
        g = got[w] = et.one(rec, x, regions, num, fresh) | {"rec": rec, "line": x}
        n.update(g["n"])
        bad += [(r, x["path"], y) for r, y in g["bad"]]
        if "leave_phase" in rec:
            owed.update(owed_of(rec))
        if g["b"] is None:
            continue
        d, many = feeds_of(say, rec, g["b"])
        n["采样"] += many
        bad += [(r, x["path"], y) for r, y in d]
        if first:
            d, c, kinds[w] = against_old(rec, x, g["x"], regions, num)
            bad += [(r, x["path"], y) for r, y in d]
            n.update(c)
    row = split = lack = None
    if first and kinds.get(et.LOOK) == "走" and et.EARLY in kinds:  # 看一眼早走的，和够 8 就走的整局相同
        d = et.entire(et.bare(got[et.LOOK]["rec"]), et.bare(got[et.EARLY]["rec"]), "该动的动在那一眼的下一步")
        bad += [(r, got[et.LOOK]["line"]["path"], f"和够 8 就走那支比，{y}") for r, y in d]
        n["甲 两支整局"] += 1
    if not first and set(got) == set(et.ARMS) and all(g["x"] for g in got.values()):
        R, X = {w: et.bare(g["rec"]) for w, g in got.items()}, {w: g["x"] for w, g in got.items()}
        d, c = et.ways(R, X)
        bad += [("几支之间", got[w]["line"]["path"], f"{r}：{y}") for w, r, y in d]
        n.update(c)
        owed.update({k: c[k] for k in ("几支 开头 步", "几支 选择 步")})
        arms = {w: et.arm(g["rec"], g["line"], g["x"]) for w, g in got.items()}
        row = et.row_of(group[0], arms)
        try:
            split, lack = et.fork({w: g["line"] for w, g in got.items()}, {w: g["rec"] for w, g in got.items()}, X, arms, regions)
            n["岔口 归类"] += 1
        except ValueError as e:
            bad.append(("几支之间", got[et.LEAVE]["line"]["path"], str(e)))
    return {"n": n, "owed": owed, "bad": bad, "row": row, "fork": split, "lack": lack, "kinds": {(w, group[0]["cell"], group[0]["episode"]): k for w, k in kinds.items()}}


def against_old(rec, x, tale, regions, num):
    """甲的一局和 S 的旧记录比 → (问题, 核了多少, 头一次离开的那一眼怎样)。"""
    old = hs.load(x["old"])
    m, e = old["meta"], x["episode"]
    want = {"batch": "main", "cell": x["cell"], "way": et.NOW if x["way"] == et.NOW else et.LEAVE, "instr": x["instr"], "episode": e, "seed": x["seed"], "git_dirty": False}
    bad = [("旧记录配没配对", f"{y} 不对") for y, v in want.items() if m.get(y) != v]
    d, c, kind = et.against_old(rec, tale, x, old, regions, num)
    return bad + d, c | {"甲 和旧记录": 1}, kind


def groups_of(X):
    out = {}
    for x in X:
        out.setdefault((x["batch"], x["cell"], x["episode"]), []).append(x)
    return out


def listed_counts(kinds):
    """登记里写的甲：每一种该有几局、是哪几号 → ({数哪一样: 应当几局}, 哪几号对不上的)。"""
    never, less, many = et.expected()
    pick = lambda w, k: {e for (way, cell, e), v in kinds.items() if (way, cell, v) == (w, "top_1", k)}
    ids = {e for w, cell, e in kinds if (w, cell) == (et.LOOK, "top_1")}
    twice = sum((w, cell) == (et.LOOK, "drawer_8") for w, cell, _ in kinds)
    wrong = [f"{w} {k} 的编号" for w, k, want in ((et.LOOK, "没离开", never), (et.LOOK, "接着抬", less), (et.LOOK, "走", ids - never - less), (et.EARLY, "没离开", never), (et.EARLY, "走", ids - never)) if pick(w, k) != want]
    return {"甲 整局 now": 30, "甲 整局 leave": 30, "甲 整局 blind": 30, "甲 整局 look": len(never) + len(less), "甲 整局 early": len(never), "甲 该动 look": many + twice, "甲 该动 early": 30 - len(never), "甲 两支整局": many}, wrong + ["够的局数"] * (len(ids - never - less) != many)


FOUND = ("甲 整局 now", "甲 整局 leave", "甲 整局 blind", "甲 整局 look", "甲 整局 early", "甲 该动 look", "甲 该动 early", "甲 两支整局")


def counted(res):
    """→ (核了多少, 应核多少, 少了的)。甲哪几号该怎样，照登记写的。"""
    n, owed = sum((r["n"] for r in res), Counter()), sum((r["owed"] for r in res), Counter())
    want, wrong = ({k: n[k] for k in FOUND}, []) if et.SCALE else listed_counts({k: v for r in res for k, v in r["kinds"].items()})      # 假批次里哪几号怎样，和登记写的不一样
    owed.update(want)
    return n, owed, [f"{COUNTS.get(c, c)} 应核 {owed[c]:,}，核了 {n[c]:,}" for c in owed if owed[c] != n[c]] + wrong


def first_look(say=None, fresh=None, regions=None, n_jobs=14):
    """甲：单子三第 1、3 条，设计第 7 节第 5、6 条都在里面，每次都重新核，不存结论；只印是哪一条、几局 → 全过没有。"""
    X = [x for x in et.registered() if x["batch"] == ed.CHECK]
    plans, regions = {ed.CHECK: load_json(BASE / ed.CHECK / "plan.json")}, regions or load_json(REGIONS_PATH)["instructions"]
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words(), regions, fresh or fresh_of(X), et.rules()), groups_of(X).values(), chunksize=2)
    bad, (n, _, short) = [b for r in res for b in r["bad"]], counted(res)
    print(f"甲：{len(X)} 局、{n['步']:,} 步（策略发的 {n['策略发的步']:,}，不是的 {n['停住移位的步']:,}）；和旧记录整局相同的 {sum(n[k] for k in FOUND[:5])} 局（现在 {n[FOUND[0]]}、退开 {n[FOUND[1]]}、读不到肘 {n[FOUND[2]]}、看一眼 {n[FOUND[3]]}、够 8 就走 {n[FOUND[4]]}），到那一眼为止相同、下一步起不同的 {n[FOUND[5]] + n[FOUND[6]]} 局（看一眼 {n[FOUND[5]]}、够 8 就走 {n[FOUND[6]]}），看一眼和够 8 就走整局相同的 {n[FOUND[7]]} 局；"
          f"有问题的 {len({p for _, p, _ in bad})} 局 {[f'［{r}］{p} {w}' for r, p, w in bad[:4]] or ''}{'；少核了：' + '；'.join(short) if short else ''}", flush=True)
    return not bad and not short and len(X) > 0


# ======================================================================
# 从头核
# ======================================================================
def recount(extra=()):
    """另写的脚本从原始记录重算 → ({数, 支, 岔口, 命令差} 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(ELSE), str(BASE), *extra], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本半小时没有跑完"
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def same_value(x, y):
    """浮点数差不到 1e-9 算一样；整数、步号、过没过、说法要完全一样。分数是 [分子, 分母]，两个整数，一个都不许差。"""
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(same_value(x[k], y[k]) for k in x)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same_value, x, y))
    if type(x) is float and type(y) is float:
        return abs(x - y) < 1e-9
    return type(x) is type(y) and x == y


def differ(R, rows, F, other):
    """报表的数、逐局的每一项、岔口表的每一行，和另写的比 → (数里不同的, 逐局里不同的, 岔口里不同的, 几个数, 几支, 几行)。"""
    a, b = et.numbers(R), other["数"]
    nums = [k for k in sorted({*a, *b}) if k not in a or k not in b or not same_value(a[k], b[k])]
    A, B, each = wt.tame(et.steps_of(rows)), other["支"], []
    for z in sorted({*A, *B}):
        if z not in A or z not in B:
            each.append(f"{z}：有没有这一支")
            continue
        each += [f"{z}：{et.KEY_SAY[c]}" for c, p, q in zip(et.KEYS, A[z], B[z]) if not same_value(p, q)] + ["长度"] * (len(A[z]) != len(B[z]))
    key = lambda f: f"{f['格']} {f['编号']}"
    P, Q = {key(f): f for f in wt.tame(F)}, {key(f): f for f in other["岔口"]}
    split = [f"{z}：岔口{'有没有这一行' if z not in P or z not in Q else '这一行'}" for z in sorted({*P, *Q}) if z not in P or z not in Q or not same_value(P[z], Q[z])] + ["岔口：有重复的行"] * (len(P) != len(F) or len(Q) != len(other["岔口"]))
    return nums, each, split, len(b), len(B), len(Q)


def cost(name, steps):
    q = [json.loads(x) for x in (BASE / name / "queue.jsonl").read_text().splitlines()]
    return [name, f"{len(load_json(BASE / name / 'plan.json')['tasks']):,}", f"{steps:,}", max(x["jobs"] for x in q), f"{sum(x['wall'] for x in q):.0f}", f"{sum(p.stat().st_size for p in (BASE / name).rglob('*')) / 1e6:.0f}"]


def refuse(items, bad):
    print("\n".join(item_table(items)), *(["有问题的（前 12 条）："] + [f"- {x}" for x in bad[:12]] if bad else []), "", "核对没有全过：停。没有写报表", sep="\n")
    return False


COUNTS = {"局": "一局的全部核对（局）", "步": "实发的，逐列另推（步）", "策略发的步": "其中策略发的（步）", "停住移位的步": "停住、等着、停满、抬手、移位的命令照公式另算（步）", "松手 步": "其中松手（步）", "往上 步": "其中往上（步）", "老四段 步": "其中老四段（步）", "移位 次": "移位的那一行另推（次）", "离开 次": "其中离开过的（次）", "看了 次": "其中看过那一眼的（次）",
          "余量 行": "每一行状态的余量和读得到没有（行）", "读数 步": "中间层读了那两个数几次（步）", "甲 和旧记录": "甲和 S 的旧记录比（局）", "甲 整局 now": "其中现在，整局逐位相同的（局）", "甲 整局 leave": "其中退开，整局逐位相同的（局）", "甲 整局 blind": "其中读不到肘，整局逐位相同的（局）", "甲 整局 look": "其中看一眼，没离开、不够，整局逐位相同的（局）", "甲 整局 early": "其中够 8 就走，没离开，整局逐位相同的（局）",
          "甲 该动 look": "其中看一眼，到那一眼为止相同、下一步的命令不同的（局）", "甲 该动 early": "其中够 8 就走，到那一眼为止相同、下一步的命令不同的（局）", "甲 两支整局": "看一眼早走的和够 8 就走的整局相同（局）", "几支 开头": "乙各支和现在那支，到第一次该离开以前（局）", "几支 开头 步": "其中逐位比了（步）", "几支 选择": "乙退开、够 8 就走、看一眼两两比（对）", "几支 选择 步": "其中选得一样、逐位比了（步）", "看一眼 归类": "看一眼整局该等于哪一支（局）", "岔口 归类": "岔口收了，或者写了没收的原因（局）",
          "报的事": "报的事、回的话照规矩另推（局）", "手": "手的状态、停、移位的相另推（局）", "采样": "喂的五样，从真的状态另拼（次采样）", "历史": "真的历史（次采样）", "叫": "叫模型以前、以后，真的历史和当前状态（次采样）", "点": "控制器用的那个点（局）", "点 步": "控制器用的那个点（步）", "空值": "空值只在该在的行（局）", "空值 行": "整行空值（行）",
          "超过": "策略原来的有没有超过 ±1（局）", "随机流": "每一句第一次采样的随机流（局）", "随机流 次": "随机流往前走（次采样）", "摆场景": "开局怎么摆的（局）", "逐局": "另写的脚本，逐局比（支）", "逐个岔口": "另写的脚本，岔口表逐行比（行）"}
ITEMS = (                                                           # (核对表里一行, 收哪几条的问题, 核了多少看哪几样)
    ("单 1. 甲和 S 的旧记录：现在、退开、读不到肘的整局逐位相同；看一眼、够 8 就走的，没离开的、不够的整局相同，该走的到那一眼为止相同、下一步的命令起不同；看一眼早走的和够 8 就走的整局相同", ("和旧记录逐位相同", "旧记录配没配对", "和旧记录的前段", "该动的动在那一眼的下一步"), ("甲 和旧记录", *FOUND)),
    ("单 2、4. 乙几支之间：开局、到第一次该离开以前，四支逐位相同；选得一样的那一段逐位相同；看一眼只离开过一次以内的，整局等于退开、够 8 就走里那一眼定的那一支", ("几支之间",), ("几支 开头", "几支 开头 步", "几支 选择", "几支 选择 步", "看一眼 归类")),
    ("单 3. 每一行的余量和同一行仿真状态的关节 4 另算的逐位相同；该读得到的都读得到，读不到肘那批全标读不到（两批）", ("肘的两个数",), ("余量 行",)), ("3. 访问计数：现在、退开、够 8 就走那几支一次都没读过那两个数；看一眼的只在那一眼的那一步读（两批）", ("读了几次",), ("读数 步",)),
    ("5. 那一眼：哪一步第一次升够、升了多少、那一刻的余量、选了什么、为什么走完，从状态另推（两批）", ("那一眼",), ("离开 次", "看了 次")), ("5. z0、走过了没有、在哪一段、升多少、每次移位那一行，从状态、说的话正着推（两批）", ("离开",), ("局", "移位 次", "离开 次")),
    ("5. 每一步是谁发的，用的是第几口的第几个，扔掉的是哪几个，从整口动作、状态、说的话正着推（两批）", ("谁发的",), ("局", "步", "策略发的步")), ("5. 松手、往上、老四段、停住、等着、停满、抬手的命令，照公式另算，逐位相同（两批）", ("停住、移位的命令",), ("停住移位的步", "松手 步", "往上 步", "老四段 步")), ("实发的、策略原来的、旧的那一列，逐位相同（两批）", ("实发的",), ("步",)), ("手的状态、停的第几步、旧的移位的相，另推（两批）", ("手和停住",), ("手",)),
    ("6. 报的事，次序和内容，照新入口的规矩另推，那一眼也在内（两批）", ("报的事",), ("报的事",)), ("6. 回的话，同上（两批）", ("回的话",), ("报的事",)), ("6. 停在哪一步、什么时候说、怎么收尾，照剧本另推（两批）", ("停和滑", "收尾"), ("报的事",)), ("3. 每一次采样喂的五样，和从真的状态另拼的逐位相同，没有那两个数（两批）", ("喂的五样",), ("采样",)), ("真的历史、当前状态没有被改过：采样以前、喂的时候，叫模型以前、以后（两批）", ("真的历史、当前状态",), ("历史", "叫")),
    ("随机流：每一句第一次采样是这个种子的，以后每一次都往前走了（两批）", ("随机流",), ("随机流", "随机流 次")), ("开局怎么摆的：什么都没挪，平移 0 的是登记的那几样，不滑，没有账（两批）", ("摆场景", "滑", "账"), ("摆场景",)), ("控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前那个点，每一步每一轴差不到 1e-9 毫米（两批）", ("控制器的点",), ("点", "点 步")),
    ("空值只在另推出来不是策略发的那些行，整行；别的数全部有限（两批）", ("空值",), ("空值", "空值 行")), ("策略原来的命令没有一步超过 ±1（两批）", ("策略原来的超过 ±1",), ("超过",)), ("别的：每一列的长度（两批）", ("长度",), ("局",)))
FULL = "7. 齐全：照登记的清单，每个文件一个不多一个不少；两批同一个提交，没有未提交的改动；模型、种子、起点、这一支的数"
EACH, FORKS, NUMBERS, FAR_CMD = "单 6. 另写的脚本逐局比：每一支的每一项", "单 6. 另写的脚本从原始记录另列岔口表，逐行比", "单 6. 另写的脚本从原始记录重算报表里的每一个数，判据的两端是精确分数", "单 6. 另写的脚本：不是策略发的命令照公式另算，差不到 1e-9"
TWO_WAYS, WHOLE_, GOLD, OLDS = "单 4. 第六、第七条两种算法逐对一样，差和两端也一样；岔口表每格收的加没收的，正好是这一格的局数", "7. 每一条都核全了，一局不少，应该核到的没有一样是 0；对数对；甲哪几号该怎样和登记写的一样", "1. golden 每次 10 组不变", "1. 旧记录照封存清单没有变，用以前、用完以后各核一遍"


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True, regions=None, device=None):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、{'、'.join(ed.BATCHES)}）；对照是 {et.OLD}"
    print(where, flush=True)
    before, many_sealed = sealed()
    X, bad, plans = et.registered(), [], {}
    say, regions, num = say or words(), regions or load_json(REGIONS_PATH)["instructions"], et.rules()
    text = et.DOC.read_bytes()
    if hashlib.sha256(text[text.index("# 看一眼肘（简称 T）".encode()):][:ed.DESIGN_BYTES]).hexdigest() != ed.DESIGN_SHA256:
        bad.append(("齐全", "elbow.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in ed.BATCHES:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in X if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "两批", "不在同一个提交上"))
    G, fresh = groups_of(X), fresh_of(X, device)
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say, regions, fresh, num), G.values(), chunksize=2)
    bad += [b for r in res for b in r["bad"]]
    n, owed, gaps = counted(res)
    second = [x for x in X if x["batch"] == ed.MAIN]
    owed["逐局"], steps = len(second), Counter()
    F, lack = [r["fork"] for r in res if r["fork"]], {c: Counter() for c in et.ALL}
    for key, r in zip(G, res):
        if r["lack"]:
            lack[key[1]][r["lack"]] += 1
    owed["逐个岔口"] = len(F)
    for key, r in zip(G, res):
        steps[key[0]] += r["n"]["步"]
    gold, about = golden()
    rows = [r["row"] for key, r in zip(G, res) if key[0] == ed.MAIN]
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    R, nums, each, split, told, fits, gap, twin = None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], ["有的编号不齐，没有比"], 0, True, None, "没有算"
    if all(rows):
        R = et.report(rows, F, lack)
        twin = [i for i, v in R["grouped"].items() if v["不同"] or any(v[k] != R["tests"][i][k] for k in ("diff", "lo", "hi"))] + [f"{c} 收的加没收的" for c, v in R["forks"].items() if sum(v.values()) != sum(r["cell"] == c for r in rows)]
        other, x = recount(extra)
        nums, each, split = [x], [x], [x]
        if other:
            nums, each, split, told, n["逐局"], n["逐个岔口"] = differ(R, rows, F, other)
            gap = other["命令差"]
        fits = bool(et.SCALE) or all(R["tests"][i]["n"] == v for i, v in et.PAIRS.items())
    after, _ = sealed()
    short = [f"{t}：应核 {owed[c]:,}，核了 {n[c]:,}" for c, t in COUNTS.items() if owed[c] != n[c]] + [f"{COUNTS[c]}：一样都没有核到" for c in {c for *_, cs in ITEMS for c in cs} if not n[c] and not (et.SCALE and c in FOUND)] + [w for w in gaps if "应核" not in w]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", COUNTS[c]).group(1)
    say_ = lambda c: f"{n[c]:,} {unit(c)}" + (f"{COUNTS[c].split('（')[0].removeprefix('其中')}" if COUNTS[c].startswith("其中") else "")
    items = [(FULL, not by["齐全"], f"{len(X):,} 局，提交 {plans[ed.CHECK]['commit'][:7]}，问题 {by['齐全']}")]
    items += [(t, not any(by[r] for r in rules), "，".join(map(say_, counts)) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 支，不同的 {len(each)} 项"), (FORKS, not split, f"{n['逐个岔口']:,} 行，不同 {len(split)}"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), (TWO_WAYS, not twin, f"2 条、{len(et.ALL)} 格，不同 {len(twin)}" if R else "没有算"), (FAR_CMD, gap is not None and gap < 1e-9, "没有算" if gap is None else f"最多差 {gap:.1e}"), (WHOLE_, not short and fits, f"{len(COUNTS)} 样，少了的 {len(short)}；对数{'对' if fits else '不对'}"), (GOLD, gold, about), (OLDS, not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *split, *nums, *(twin if R else ()), *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in ed.BATCHES], [[t, f"{owed[c]:,}", f"{n[c]:,}"] for c, t in COUNTS.items()]
    commit, rare = plans[ed.CHECK]["commit"], branches(rows, n)
    text = ["# 看一眼肘（T）", "", f"{where}；golden {'、'.join(GOLDENS)} 对 {GOLDEN}。两批数据在 {commit[:7]}；合成检查、核对、报表在 {batch.head()[:7]}。", "", "## 核对（设计第 7 节、单子三；第 8、9 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "实际遇到几局的分支（没遇到的由合成检查盖住）：", "", *hs.table(["分支", "几局"], rare), *et.lines(R), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["ok"], "propose": R["propose"], "commit": commit, "report_commit": batch.head(), "where": where, "items": plain_(items), "counts": full, "rare": rare, "report": R, "predictions": et.predictions(R), "read": et.reading(R), "rows": rows}
    if save:
        out = BASE / REPORT
        batch.write_new({out / "report.json": dump(rep), out / "forks.json": dump({"commit": commit, "说明": FORK_NOTE, "收了": len(F), "没收的": lack, "岔口": F}), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


FORK_NOTE = ("同一个编号，退开（接着抬）和够 8 就走（马上走）两支，到那一眼看的状态 X[t]、第 t 步的命令为止逐位相同，第 t + 1 步起分开；一行一个岔口，只收每局第一次离开。s：这次移位从 X[s] 开始；升、离起始区域是米，余量是弧度，歪是度。"
             "回来看的是同一次交接，不是主判的口径。抽屉格第一次离开以后还可能再离开（以后又离开），整串的结局属于后面整套走法。只存，不训练；两支都成、都败的照实写，不写哪种更好。"
             "将来学的时候只许用真机器人上也拿得到的：手、开口、东西和设施的位置、要去哪儿、升了多少、走了几步、肘的余量；编号、种子、支的名字、选了什么、碰着谁、仿真内部的状态、以后的事都不许喂。练和考按场景、起点成组分开，一个岔口的两支不拆；这批会先看，不能当最后的盲考。")


def branches(rows, n):
    """少见的分支各遇到几局。"""
    A = [(r, w, a) for r in rows for w, a in r["arms"].items()]
    many = lambda f: sum(bool(f(r, w, a)) for r, w, a in A)
    ended = lambda k: many(lambda r, w, a: any(v[1] == et.WHY[k] for v in a["leaves"]))
    return [["没退开、当步交还", many(lambda r, w, a: a["lost"])], ["满 30 步，升够 5 厘米没到目标", ended(et.FULL)], ["一局里离开过两次", many(lambda r, w, a: len(a["leaves"]) > 1)], ["放酒瓶到柜顶的四格，后一句本来就在区里", many(lambda r, w, a: a["home"] and r["cell"] in et.TOPS)], ["后一句本来就在区里，另两格", many(lambda r, w, a: a["home"] and r["cell"] in et.OTHERS)], ["上回正好抬完就被取消（两批）", n["正好抬完"]],
            ["看过那一眼、这次移位没走完（两批）", n["看过、没走完"]], ["乙里那一眼读不到", many(lambda r, w, a: any(v[5] is False for v in a["looks"]))], ["往上走到一半记录就完了", many(lambda r, w, a: any(v[1] is None for v in a["leaves"]))], ["早走以后还比起始区域低，要先抬", many(lambda r, w, a: any(v[1] for v in a["after"]))],
            *([k.replace("看一眼 ", "看一眼那支，"), n[k]] for k in ("看一眼 整局同退开", "看一眼 整局同够 8 就走", "看一眼 整局同两支", "看一眼 离开过两次以上")), ["到了 980 步", many(lambda r, w, a: a["finish"] == "max_total_steps")]]


# ======================================================================
# 假批次
# ======================================================================
SMALL = {200: 10, 30: 4, 7: 2}                                      # 故意弄错时用缩小的规模：乙每格每支 10 个编号，甲瓶·碗炉每支 4 个、抽屉 2 个；5 个起点，重抽 300 次
INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_old(job):
    """S 的一局旧记录，由 S 的接线造。"""
    from cerebel.evaluation import elbow_synth as syn
    path, t = job
    save(path, syn.play_old(t))


def fake_new(job):
    from cerebel.evaluation import elbow_synth as syn
    path, x, more, kw = job
    save(path, syn.play(syn.task_of(x), **kw), **INFO, **more)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：旧记录，封存 → 甲、乙 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import elbow_synth as syn
    keep, root, said, me = BASE, Path(root), io.StringIO(), sys.modules[__name__]
    patch = [mock.patch.object(ad, "STARTS", 5 if small else ad.STARTS), mock.patch.object(et, "DRAWS", 300 if small else et.DRAWS), mock.patch.object(et, "SCALE", SMALL if small else {}), mock.patch.object(et, "OLD", str(root / "old"))]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "T"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            (root / "regions.json").write_text(json.dumps({"instructions": syn.REGIONS}))
            say, X = (dict(syn.syn.VEC), None), et.registered()
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.map(fake_old, {x["old"]: (x["old"], syn.task_of(x)) for x in X if x["old"]}.values(), chunksize=1)
                mine, own = sorted(str(p) for p in (root / "old").rglob("*.npz")), root / "oed.sha256"
                own.write_text("".join(f"{digest_of(p)}  {p}\n" for p in mine))
                stack.enter_context(mock.patch.object(me, "SEALS", {str(own): (len(mine), digest_of(own))}))
                for name in ed.BATCHES:
                    some = [x for x in X if x["batch"] == name]
                    pool.map(fake_new, [(BASE / x["path"], x, {"git_commit": batch.head(), "batch": name}, {}) for x in some], chunksize=2)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in some], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(some)}))
                with mock.patch.object(et, "SCALE", SMALL if small else {0: 0}):      # 假批次里甲触发几局，和登记写的不一样
                    same = first_look(say, fresh_of([x for x in X if x["batch"] == ed.CHECK], "cpu"), syn.REGIONS, n_jobs)
            quiet = said.getvalue()
            extra = ["--regions", str(root / "regions.json"), "--many", str(SMALL[200] if small else 200), "--starts", str(ad.STARTS), "--draws", str(et.DRAWS)]
            stack.enter_context(mock.patch.object(et, "SCALE", SMALL if small else {0: 0}))
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, regions=syn.REGIONS, device="cpu", **kw)
            caught = spoils(ok, X) if spoil else {}                 # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / REPORT / "report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 看一眼的七条", "## 够 8 就走，对现在的同样五条", "## 提议哪一支", "## 做成：每一格、每一支", "## 照那一刻的余量分档", "### 手回来", "### 整串真的成", "### 酒瓶还在该在的地方", "## 岔口表收了几行", "## 看一眼 − 现在", "## 够 8 就走 − 退开", "## 各句做成多少", "## 几步，提前结束的", "## 碰倒别的，酒瓶还站不站着", "## 每次交接：离开", "## 那一眼", "## 早走以后", "## 松手、往上、横着走", "## 手碰上层抽屉", "抽屉·碗·开炉，上层抽屉：", "瓶·等·碗炉，等着的 80 步：", "## 预测", "## 照第 8 节怎么读", "## 开销")
            fits = small or went and all(went["report"]["tests"][i]["n"] == v for i, v in et.PAIRS.items())
            fine = same and went and fits and all(x in text for x in heads) and len(went["predictions"]) == 16 and (BASE / REPORT / "forks.json").exists() and "做成" not in quiet and "None" not in text and "nan" not in text.lower() and all(good for _, good, _ in went["items"])
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, FORKS, NUMBERS, FAR_CMD)) + "；跑批、甲逐局核的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(dict.fromkeys(r)) or '没有抓住'}" for k, (_, r) in caught.items() if k != CLEAN)))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok, X):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import elbow_synth as syn
    got, me = {}, sys.modules[__name__]
    head = lambda s: next(t for t in (*(t for t, *_ in ITEMS), FULL, EACH, FORKS, NUMBERS, FAR_CMD, TWO_WAYS, WHOLE_, OLDS) if s in t)[:16]
    full, olds, each, split, nums, twice, count, front, twin, slack, reads, sight, gone, cmd, feed, start, point, null = map(head, ("齐全：照登记", "照封存清单没有变", "脚本逐局比", "另列岔口表", "报表里的每一个数", "两种算法", "每一条都核全了", "单 1.", "单 2、4.", "关节 4 另算的", "访问计数", "5. 那一眼", "5. z0", "5. 松手", "喂的五样", "随机流：", "控制器收到的目标", "空值只在"))
    find = lambda b, c, w, i=0: [x for x in X if (x["batch"], x["cell"], x["way"]) == (b, c, w)][i]

    def nth(b, c, w, ok):
        """这一格这一支里，头一个记录合要求的。"""
        return next(x for x in X if (x["batch"], x["cell"], x["way"]) == (b, c, w) and ok(hs.load(BASE / x["path"])["meta"]["moves"]))
    seen = lambda go: lambda M: bool(M and M[0]["glance"] and M[0]["glance"]["go"] is go and M[0]["why"] in (("spare", "risen") if go else ("near", "steps")))
    A, B, D = nth("main", "top_1", "look", seen(True)), find("main", "top_1", "now", 1), nth("main", "top_1", "look", seen(False))
    C, E, H = nth("check", "top_1", "look", seen(True)), nth("check", "top_1", "leave", lambda M: bool(M and M[0]["left"])), nth("check", "top_1", "blind", lambda M: bool(M and M[0]["left"]))
    L, V = (next(x for x in X if x["batch"] == "main" and (x["cell"], x["way"], x["episode"]) == ("top_1", w, A["episode"])) for w in ("leave", "early"))
    a, b, c, d, e, h, l_, v = (BASE / x["path"] for x in (A, B, C, D, E, H, L, V))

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

    def anew(x, *pairs):
        """这一局重跑一遍，跑的时候就弄错。"""
        return [BASE / x["path"]], lambda: fake_new((BASE / x["path"], x, {"git_commit": batch.head(), "batch": x["batch"]}, {"how": syn.broken(*pairs)}))
    nudge, meta, plan = syn.nudge, syn.meta, BASE / "main/plan.json"
    # 清单、来源、旧记录
    attempt("少一个回合", [a], a.unlink, by=full)
    attempt("清单少一局，文件也少", [plan, a], lambda: (a.unlink(), rewrite(plan, lambda x: x.update(tasks=[t for t in x["tasks"] if t["file"] != A["file"]]))[1]()), by=full)
    ghost = BASE / "main/steps/top_1_look_ep900.npz"
    attempt("多跑了一局", [plan], lambda: (save(ghost, hs.load(a)), rewrite(plan, lambda x: x["tasks"].append({"file": f"steps/{ghost.name}"}))[1]()), by=full, made=[ghost])
    attempt("没有提交干净", *record(a, meta(lambda m: m.update(git_dirty=True))), by=full)
    attempt("两批不在同一个提交上", *rewrite(plan, lambda x: x.update(commit="别的")), by=full)
    attempt("乙用了 S 那一段的种子", *record(b, meta(lambda m: m.update(seed=m["seed"] - 100_000))), by=full)
    attempt("这一支的线不是登记的", *record(a, meta(lambda m: m["look"].update(need=0.05))), by=full)
    attempt("两支的文件换了", [a, b], lambda: (lambda x, y: (a.write_bytes(y), b.write_bytes(x)))(a.read_bytes(), b.read_bytes()), by=full)
    attempt("旧记录变了一个文件", *record(C["old"], meta(lambda m: m.update(别的=1))), by=olds)
    attempt("封存清单被换掉", [next(iter(SEALS))], lambda: Path(next(iter(SEALS))).write_text(Path(next(iter(SEALS))).read_text() + "\n"), by=olds)
    attempt("规模少算：甲只核了两局", patch=lambda: mock.patch.object(et, "SCALE", {**et.SCALE, 30: 2}), by=full)
    real = et.registered
    attempt("和旧记录配错了编号", patch=lambda: mock.patch.object(et, "registered", lambda: [dict(x, old=x["old"] and x["old"].replace("ep600", "ep601")) for x in real()]), by=front)
    # 跑的时候就弄错
    for what, x, name, by in (("余量的正负号反了", A, "余量的正负号反了，中间层", sight), ("早走以后还往上抬", A, "早走以后还往上抬", cmd), ("够 8 就走那支也读了肘", V, "够 8 就走那支也读了肘", reads), ("看一眼那支没看肘", D, "看一眼那支没看肘", sight), ("余量进了策略的输入", A, "余量进了策略的输入", feed), ("读不到那支标成了读得到", H, "读不到那支标成了读得到", slack)):
        attempt(what, *anew(x, *syn.MUTANTS[name][0]), by=by)
    # 记录里弄错的，在整批里也要停下
    for what, p, g, by in (("甲：退开那支状态差末位", e, nudge("state_eef_quat", (3, 1)), front), ("甲：读不到肘那支空值行少了一格", h, lambda r: r["action_policy"].__setitem__((int(np.flatnonzero(r["follow_who"])[0]), 2), 0), front), ("甲：看一眼，那一眼以前差末位", c, nudge("state_obj_pos", (3, 2, 0)), front), ("甲：看一眼早走以后，和够 8 就走的不同", c, nudge("state_obj_quat", (-1, 1, 0)), front), ("乙：离开以前差末位", a, nudge("state_obj_pos", (3, 2, 0)), twin), ("乙：看一眼的最后一步差末位", a, nudge("state_site_pos", (-1, 2, 0)), twin),
                           ("升多少记错", a, meta(lambda m: m["moves"][0].update(rise=0.09)), gone), ("那一眼选了什么记反", a, meta(lambda m: m["moves"][0]["glance"].update(go=False)), sight), ("余量那一列差末位", a, nudge("state_arm_slack", 5), slack), ("喂的手差末位", a, nudge("follow_hand", (2, 1, 0)), feed), ("后来有一次采样的随机流不同", b, meta(lambda m: m["samples"][-1].update(noise=m["samples"][-2]["noise"])), start), ("控制器的点差一点", l_, nudge("follow_point", (7, 1), lambda y: y + 2e-12), point), ("空值行少了一格", a, lambda r: r["action_policy"].__setitem__((int(np.flatnonzero(r["follow_who"])[0]), 2), 0), null)):
        attempt(what, *record(p, g), by=by)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (nudge("leave_z0", int(np.flatnonzero(r["leave_known"])[0]))(r), r["meta"]["feeds"][-1].update(proprio="x"))), by=feed)
    # 少核了
    one_, feeds_, ways_ = et.one, feeds_of, et.ways
    attempt("少核几局", patch=lambda: mock.patch.object(et, "one", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x["cell"] == "rack_1" else y)(one_(rec, x, *z))), by=count)
    attempt("有一格的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, b_: ([], 0) if rec["meta"].get("cell") == "top_9" else feeds_(say, rec, b_)), by=count)
    attempt("有一局几支之间没有比", patch=lambda: mock.patch.object(et, "ways", lambda R, X_: ([], Counter()) if R[et.NOW]["meta"]["episode"] == 3 else ways_(R, X_)), by=count)
    # 数法：核对记录看不出来，靠另写的脚本
    arm_ = et.arm

    def mine(key, how, when=lambda line: True):
        def g(rec, line, x):
            y = arm_(rec, line, x)
            if when(line):
                y[key] = how(y, rec, line, x)
            return y
        return lambda: mock.patch.object(et, "arm", g)
    attempt("整串真的成没有看末帧", patch=mine("true", lambda y, *_: y["won"]), by=each)
    attempt("酒瓶留得住没有看报没报完成", patch=mine("kept", lambda y, *_: y["held"][0]), by=each)
    attempt("手回得来没有看离多远", patch=mine("back", lambda y, rec, line, x: bool(x.checks and x.checks[0]["repositioned"])), by=each)
    attempt("碰倒漏扣了碗", patch=lambda: mock.patch.object(et.RULES, "knocked", lambda rec, free, real=et.RULES.knocked: real(rec, tuple(o for o in free if o != et.st.BOWL))), by=each)
    attempt("早走的算成了满 30 步", patch=mine("leaves", lambda y, *_: [[r[0], et.WHY[et.FULL] if r[1] == et.WHY[et.SPARE] else r[1], *r[2:]] for r in y["leaves"]]), by=each)
    attempt("那一眼的余量读早一步", patch=mine("looks", lambda y, rec, line, x: [[*r[:4], r[4] and float(x.eye_slack[r[1] - 1]), *r[5:]] for r in y["looks"]]), by=each)
    attempt("早走以后的余量最小，少看了那一眼那一行", patch=mine("after", lambda y, *_: [[*r[:3], r[3] + 1e-3, *r[4:]] for r in y["after"]]), by=each)
    # 岔口表
    fork_ = et.fork

    def forged(g):
        def h_(*z):
            x, why = fork_(*z)
            return (g(x, z) if x else x), why
        return lambda: mock.patch.object(et, "fork", h_)
    attempt("岔口表两支贴反了", patch=forged(lambda x, z: x | {"接着抬": x["马上走"], "马上走": x["接着抬"]}), by=split)
    attempt("岔口表拿错了交接：固定取第一条", patch=forged(lambda x, z: x | {"第几次交接": 1}), by=split)
    attempt("岔口表照主判的口径写回没回来", patch=forged(lambda x, z: x | {k: x[k] | {"回来": z[3][w]["back"]} for k, w in (("接着抬", et.LEAVE), ("马上走", et.EARLY))}), by=split)
    attempt("岔口表的余量写成了抬完那一刻的", patch=forged(lambda x, z: x | {"余量": float(z[2][et.LEAVE].eye_slack[x["t"] + 1])}), by=split)
    attempt("岔口表把没升够的也算没有离开过", patch=lambda: mock.patch.object(et, "fork", lambda *z: (lambda x, why: (x, et.NEVER_LEFT if why == et.TOO_LOW else why))(*fork_(*z))), by=nums)
    attempt("分档的边算到了左边那一档", patch=lambda: mock.patch.object(et, "bin_of", lambda m: sum(m > y + 0.05 for y in et.EDGES)), by=split)
    # 判据
    attempt("重抽表用了 S 的种子", patch=lambda: mock.patch.object(et, "SEED_DRAW", 20271230), by=nums)
    attempt("后面减前面，减反了", patch=lambda: mock.patch.object(et.st, "pairs", lambda rows, cell, key, *z, real=et.st.pairs: [(s_, y, x) for s_, x, y in real(rows, cell, key, *z)]), by=nums)
    attempt("第六条减成了退开", patch=lambda: mock.patch.dict(et.TESTS, {"六": ("back", et.TOPS, et.LOOK, et.LEAVE)}), by=nums)
    attempt("第七条混进了抽屉那格", patch=lambda: mock.patch.dict(et.TESTS, {"七": ("back", (*et.TOPS, "drawer_8"), et.LOOK, et.LEAVE)}), by=nums)
    attempt("第五条漏了一格", patch=lambda: mock.patch.dict(et.TESTS, {"五": ("bump", et.ALL[:-1], et.LOOK, et.NOW)}), by=nums)
    attempt("判据判反了", patch=lambda: mock.patch.object(et, "passes", lambda c_, i, real=et.passes: not real(c_, i)), by=nums)
    attempt("停点的线看错", patch=lambda: mock.patch.object(et, "STOP_LINE", 1000), by=nums)
    attempt("提议总是提议看一眼", patch=lambda: mock.patch.object(et, "propose", lambda *z: (et.LOOK, "")), by=nums)
    attempt("预测的边界看错", patch=lambda: mock.patch.dict(et.BETS["Claude"], {"八": (None, -100, 100), "一": (False, -100, 100)}), by=nums)
    group_ = et.grouped
    attempt("按组算的那一种，够的不够的弄反了", patch=lambda: mock.patch.object(et, "grouped", lambda rows, pick: (lambda G: {"六": G["七"], "七": G["六"]})(group_(rows, pick))), by=twice)
    # 一局的一项、一个数差一点：另写的那边
    recount_ = recount

    def told(g):
        def h_(*z):
            x, y = recount_(*z)
            g(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", h_)
    line = f"top_1 look {A['episode']}"
    attempt("重算里一局的步数差一", patch=told(lambda x: x["支"][line].__setitem__(et.KEYS.index("steps"), x["支"][line][et.KEYS.index("steps")] + 1)), by=each)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=each)
    attempt("重算里岔口表少一行", patch=told(lambda x: x["岔口"].pop()), by=split)
    attempt("重算里岔口的步号差一", patch=told(lambda x: x["岔口"][0].update(t=x["岔口"][0]["t"] + 1)), by=split)
    attempt("重算里第一条的下界，分子差 1", patch=told(lambda x: x["数"]["T tests 一 lo"].__setitem__(0, x["数"]["T tests 一 lo"][0] + 1)), by=nums)
    attempt("重算里一个中位数差 1e-6", patch=told(lambda x: x["数"].update({"T cells top_1 look 第 1 次交接 升 中位": x["数"]["T cells top_1 look 第 1 次交接 升 中位"] + 1e-6})), by=nums)
    attempt("重算里命令差得多", patch=told(lambda x: x.update(命令差=1e-6)), by=FAR_CMD[:16])
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    return got


def synth():
    from cerebel.evaluation import elbow_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# T：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain_(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=ed.OUT)
    parsers["run"].add_argument("batch", choices=ed.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=ed.BATCHES)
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
