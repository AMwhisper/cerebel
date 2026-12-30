"""放完先退开（S）的运行入口。设计、判据、登记见 docs/gen2/leave.md，跑批用的数在 evaluation/leave_design.py；核对那边的清单从设计原文、登记里读（leave_stats.registered）。

    python scripts/gen2_leave.py synth          # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下
    python scripts/gen2_leave.py run check      # 甲：和 R 关着的旧记录逐位比，180 局；有一个数不同就停
    python scripts/gen2_leave.py run main       # 乙：六格，2,800 局；甲每次都从头重新核过才跑
    python scripts/gen2_leave.py verify         # 从头核，出五条和全部报表 → report/
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_leave/<哪一次>，动手以前、登记、代码各录一次；run main 和 verify 都会核）

输出在 runs/gen2_leave/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录只读，用以前、用完以后各照封存清单核一遍。两批在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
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
from cerebel.evaluation import leave_design as ld
from cerebel.evaluation import leave_stats as lt
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.pause_design import SCENE as TASK_OF

BASE, SEALS = Path(ld.OUT), dict(ld.SEAL)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", [f"runs/refactor_golden/gen2_leave/{x}" for x in ("before", "registered", "code")]
ELSE = Path(__file__).with_name("gen2_leave_recount.py")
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
    if name == ld.MAIN:
        p = BASE / ld.CHECK / "plan.json"
        if not p.exists() or batch.missing(BASE / ld.CHECK, load_json(p)["tasks"]):
            raise SystemExit("甲还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit("两批要在同一个提交上跑：现在的提交和甲的不同")
    bad, n = sealed()
    print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    if bad:
        raise SystemExit("旧记录变了")
    if name == ld.MAIN:
        if not first_look():
            raise SystemExit("甲没有核过：乙一局都不跑")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录齐，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": ld.DESIGN_SHA256, "tasks": ld.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name == ld.MAIN or first_look())


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import leave as lv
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
            sc = lv.place(scene, t, specs[k]["goal"])
            log = lv.LeaveLog(sc, kit.goals)
            r, full = lv.flow(sc, kit, root, t, scene.init_states[t["start"]], log)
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
    return {s: lt.RULES.rs.digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


def fresh_of(X, device=None):
    seeds = sorted({ad.SEED + ad.STEP * x["instr"] + x["episode"] + n * lt.RULES.SEED_STEP for x in X for n in range(5)})
    if device is not None:
        return digests(seeds, device)
    with get_context("spawn").Pool(1) as one:                       # 另起进程用显卡：这个进程后面还要 fork
        return one.apply(digests, (seeds, "cuda"))


def feeds_of(say, rec, b):
    import torch
    torch.set_num_threads(1)
    return lt.RULES.feeds(rec, b, {t: torch.from_numpy(v) for t, v in say[0].items()}, say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config(), lt.RULES.places())


def sourced(rec, x, plan):
    """来源：这个文件该是哪一局；提交、模型、种子、起点、这一支的数。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"batch": x["batch"], "file": x["file"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "cell": x["cell"], "way": x["way"], "instr": k, "episode": e,
            "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": TASK_OF[k], "layout": ad.HERE, "fixtures": "random", "start_desc": f"init_states[{e % ad.STARTS}]", "limit": lt.rules()[1]["most"]}
    y = lt.rules()[0][x["way"]]
    want["away"] = {"up": y.up, "to": y.to, "least": y.least, "near": y.near, "wide": y.wide, "open_steps": y.let, "steps": y.most}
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
    return {"步": T, "策略发的步": mine, "停住移位的步": T - mine, "点 步": T, "空值 行": T - mine, "采样": times, "历史": times, "叫": times, "随机流 次": times, "松手 步": int((rec["leave_phase"] == 1).sum()), "往上 步": int((rec["leave_phase"] == 2).sum()), "老四段 步": int((rec["phase"] >= 0).sum()), "移位 次": len(rec["meta"]["moves"]), "离开 次": sum(v["left"] for v in rec["meta"]["moves"])}


def check_group(plans, say, regions, fresh, num, group):
    """同一格、同一个编号的几支：读记录、核来源，照 leave_stats 核到底；甲和旧记录比，乙各支和现在那支比，再数成一行。遇到不过的接着核。"""
    n, owed, bad, arms, got = Counter(), Counter(), [], {}, {}
    first = group[0]["batch"] == ld.CHECK
    for x in group:
        p = BASE / x["path"]
        moves = first and x["cell"] == "chain_2_1" and x["way"] == lt.LEAVE      # 甲里该动的那一批
        owed.update({"局": 1, "点": 1, "空值": 1, "超过": 1, "报的事": 1, "手": 1, "随机流": 1, "摆场景": 1, "甲 整局": first and not moves, "甲 该动的": moves, "两支": not first and x["way"] != lt.NOW})
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        rec = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["batch"]])]
        g = got[x["way"]] = lt.one(rec, x, regions, num, fresh) | {"rec": rec}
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
            d, c = against_old(rec, x, g["x"], regions, num, moves)
            bad += [(r, x["path"], y) for r, y in d]
            n.update(c)
        else:
            arms[x["way"]] = lt.arm(rec, x, g["x"])
    if not first and lt.NOW in got and got[lt.NOW]["x"]:
        for x in group:
            g = got.get(x["way"])
            if x["way"] == lt.NOW or not g or not g["x"]:
                continue
            d, s, all_ = lt.twins(got[lt.NOW]["rec"], g["rec"], got[lt.NOW]["x"], g["x"])
            bad += [(r, x["path"], y) for r, y in d]
            n.update({"两支": 1, "两支 步": s, f"两支 整局 {x['way']}": all_, f"两支 分开 {x['way']}": not all_})
            owed["两支 步"] += s
    row = lt.row_of(group[0], arms) if not first and len(arms) == len(group) else None
    return {"n": n, "owed": owed, "bad": bad, "row": row}


def against_old(rec, x, tale, regions, num, moves):
    """甲的一局和 R 关着的那一局比 → (问题, 核了多少)。"""
    old = hs.load(x["old"])
    m, e = old["meta"], x["episode"]
    want = {"batch": "calm", "cell": x["cell"], "way": "off", "instr": x["instr"], "episode": e, "seed": ad.SEED + ad.STEP * x["instr"] + e, "git_dirty": False}
    bad = [("旧记录配没配对", f"{y} 不对") for y, v in want.items() if m.get(y) != v]
    if not moves:
        return bad + lt.as_old(rec, old), {"甲 整局": 1}
    was, d = lt.story(old, dict(x, way=lt.NOW), regions, num)       # 在第几步会触发，从旧记录自己推
    if d:
        return bad + [("旧记录配没配对", "推不出来")], {}
    s, c = was.first, {"甲 该动的": 1}
    if s is None:
        return bad + lt.as_old(rec, old), c | {"甲 没有触发": 1}
    c |= {"甲 触发": 1, "甲 先松手": was.shut, "甲 直接抬": not was.shut, "甲 前段 步": s}
    return bad + ([("该动的动在该动的那一步", "不是同一步")] if tale.first != s else []) + lt.front(rec, old, s, "和旧记录的前段") + lt.should_differ(rec, old, s), c


def groups_of(X):
    out = {}
    for x in X:
        out.setdefault((x["batch"], x["cell"], x["episode"]), []).append(x)
    return out


FOUND = ("甲 触发", "甲 先松手", "甲 直接抬", "甲 没有触发")


def counted(res):
    """→ (核了多少, 应核多少, 少了的)。甲触发几局，照登记写的数。"""
    n, owed = sum((r["n"] for r in res), Counter()), sum((r["owed"] for r in res), Counter())
    many, let, up = lt.expected()
    owed.update({k: n[k] for k in FOUND} if lt.SCALE else dict(zip(FOUND, (many, let, up, owed["甲 该动的"] - many))))      # 假批次触发几局，和登记写的不一样
    return n, owed, [f"{COUNTS.get(c, c)} 应核 {owed[c]:,}，核了 {n[c]:,}" for c in owed if owed[c] != n[c]]


def first_look(say=None, fresh=None, regions=None, n_jobs=14):
    """甲：登记的核对第 1、2、4、5 条都在里面，每次都重新核，不存结论；只印是哪一条、几局 → 全过没有。"""
    X = [x for x in lt.registered() if x["batch"] == ld.CHECK]
    plans, regions = {ld.CHECK: load_json(BASE / ld.CHECK / "plan.json")}, regions or load_json(REGIONS_PATH)["instructions"]
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words(), regions, fresh or fresh_of(X), lt.rules()), groups_of(X).values(), chunksize=2)
    bad, (n, _, short) = [b for r in res for b in r["bad"]], counted(res)
    print(f"甲：{len(X)} 局、{n['步']:,} 步（策略发的 {n['策略发的步']:,}，不是的 {n['停住移位的步']:,}）；和旧记录整局相同的 {n['甲 整局']} 局，该动的 {n['甲 该动的']} 局（触发 {n['甲 触发']}：先松手 {n['甲 先松手']}、直接抬 {n['甲 直接抬']}；没有触发 {n['甲 没有触发']}）；"
          f"有问题的 {len({p for _, p, _ in bad})} 局 {[f'［{r}］{p} {w}' for r, p, w in bad[:4]] or ''}{'；少核了：' + '；'.join(short) if short else ''}", flush=True)
    return not bad and not short and len(X) > 0


# ======================================================================
# 从头核
# ======================================================================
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
    a, b = lt.numbers(R), other["数"]
    nums = [k for k in sorted({*a, *b}) if k not in a or k not in b or not same_value(a[k], b[k])]
    A, B, each = wt.tame(lt.steps_of(rows)), other["支"], []
    for z in sorted({*A, *B}):
        if z not in A or z not in B:
            each.append(f"{z}：有没有这一支")
            continue
        each += [f"{z}：{lt.KEY_SAY[c]}" for c, p, q in zip(lt.KEYS, A[z], B[z]) if not same_value(p, q)] + ["长度"] * (len(A[z]) != len(B[z]))
    return nums, each, len(b), len(B)


def cost(name, steps):
    q = [json.loads(x) for x in (BASE / name / "queue.jsonl").read_text().splitlines()]
    return [name, f"{len(load_json(BASE / name / 'plan.json')['tasks']):,}", f"{steps:,}", max(x["jobs"] for x in q), f"{sum(x['wall'] for x in q):.0f}", f"{sum(p.stat().st_size for p in (BASE / name).rglob('*')) / 1e6:.0f}"]


def refuse(items, bad):
    print("\n".join(item_table(items)), *(["有问题的（前 12 条）："] + [f"- {x}" for x in bad[:12]] if bad else []), "", "核对没有全过：停。没有写报表", sep="\n")
    return False


COUNTS = {"局": "一局的全部核对（局）", "步": "实发的，逐列另推（步）", "策略发的步": "其中策略发的（步）", "停住移位的步": "停住、等着、停满、抬手、移位的命令照公式另算（步）", "松手 步": "其中松手（步）", "往上 步": "其中往上（步）", "老四段 步": "其中老四段（步）", "移位 次": "移位的那一行另推（次）", "离开 次": "其中离开过的（次）",
          "甲 整局": "甲不该动的：和旧记录整局逐位相同（局）", "甲 该动的": "甲该动的：和旧记录比（局）", "甲 触发": "其中会触发的（局）", "甲 先松手": "其中先松手的（局）", "甲 直接抬": "其中直接抬的（局）", "甲 没有触发": "其中没有触发、整局相同的（局）", "两支": "乙各支和现在那支比（局）", "两支 步": "乙各支和现在那支逐位比（步）",
          "报的事": "报的事、回的话照规矩另推（局）", "手": "手的状态、停、移位的相另推（局）", "采样": "喂的五样，从真的状态另拼（次采样）", "历史": "真的历史（次采样）", "叫": "叫模型以前、以后，真的历史和当前状态（次采样）", "点": "控制器用的那个点（局）", "点 步": "控制器用的那个点（步）", "空值": "空值只在该在的行（局）", "空值 行": "整行空值（行）",
          "超过": "策略原来的有没有超过 ±1（局）", "随机流": "每一句第一次采样的随机流（局）", "随机流 次": "随机流往前走（次采样）", "摆场景": "开局怎么摆的（局）", "逐局": "另写的脚本，逐局比（支）"}
ITEMS = (                                                           # (核对表里一行, 收哪几条的问题, 核了多少看哪几样)
    ("甲 1. 不该动的（now 30 局，leave 四格 120 局）：和 R 关着的同格同号共有的列、记的事逐位相同，空值的行、报的事、回的话也在内", ("和旧记录逐位相同", "旧记录配没配对"), ("甲 整局",)), ("甲 2. 该动的（接·瓶碗 leave 30 局）：到开始移位以前和旧记录逐位相同，从那一步的命令起不同；没有触发的整局相同", ("和旧记录的前段", "该动的动在该动的那一步"), ("甲 该动的", "甲 触发", "甲 先松手", "甲 直接抬", "甲 没有触发")),
    ("乙 3. 各支和现在那支：开局的状态、种子、起点相同，到第一次会触发的那次移位以前逐位相同；没有触发的、只松手那支开口够的，整局相同", ("两支之间",), ("两支", "两支 步")), ("4. z0、走过了没有、在哪一段、升多少、每次移位那一行，从状态、说的话正着推（两批）", ("离开",), ("局", "移位 次", "离开 次")),
    ("4. 每一步是谁发的，用的是第几口的第几个，扔掉的是哪几个，从整口动作、状态、说的话正着推（两批）", ("谁发的",), ("局", "步", "策略发的步")), ("4、5. 松手、离开、老四段、停住、等着、停满、抬手的命令，照公式另算，逐位相同（两批）", ("停住、移位的命令",), ("停住移位的步", "松手 步", "往上 步", "老四段 步")), ("实发的、策略原来的、旧的那一列，逐位相同（两批）", ("实发的",), ("步",)), ("手的状态、停的第几步、旧的移位的相，另推（两批）", ("手和停住",), ("手",)),
    ("6. 报的事，次序和内容，照新入口的规矩另推（两批）", ("报的事",), ("报的事",)), ("6. 回的话，同上（两批）", ("回的话",), ("报的事",)), ("6. 停在哪一步、什么时候说、怎么收尾，照剧本另推（两批）", ("停和滑", "收尾"), ("报的事",)), ("每一次采样喂的五样，和从真的状态另拼的逐位相同（两批）", ("喂的五样",), ("采样",)), ("真的历史、当前状态没有被改过：采样以前、喂的时候，叫模型以前、以后（两批）", ("真的历史、当前状态",), ("历史", "叫")),
    ("随机流：每一句第一次采样是这个种子的，以后每一次都往前走了（两批）", ("随机流",), ("随机流", "随机流 次")), ("开局怎么摆的：什么都没挪，平移 0 的是登记的那几样，不滑，没有账（两批）", ("摆场景", "滑", "账"), ("摆场景",)), ("单 5. 控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前那个点，每一步每一轴差不到 1e-9 毫米（两批）", ("控制器的点",), ("点", "点 步")),
    ("单 5. 空值只在另推出来不是策略发的那些行，整行；别的数全部有限（两批）", ("空值",), ("空值", "空值 行")), ("单 5. 策略原来的命令没有一步超过 ±1（两批）", ("策略原来的超过 ±1",), ("超过",)), ("别的：每一列的长度（两批）", ("长度",), ("局",)))
FULL = "7. 齐全：照登记的清单，每个文件一个不多一个不少；两批同一个提交，没有未提交的改动；模型、种子、起点、这一支的数"
EACH, NUMBERS, FAR_CMD = "单 7. 另写的脚本逐局比：每一支的每一项", "单 7. 另写的脚本从原始记录重算报表里的每一个数，判据的两端是精确分数", "单 7. 另写的脚本：不是策略发的命令照公式另算，差不到 1e-9"
WHOLE_, GOLD, OLDS = "7. 每一条都核全了，一局不少，应该核到的没有一样是 0；对数对", "1. golden 每次 10 组不变", "1. 旧记录照封存清单没有变，用以前、用完以后各核一遍"


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True, regions=None, device=None):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、{'、'.join(ld.BATCHES)}）；对照是 {lt.OLD}"
    print(where, flush=True)
    before, many_sealed = sealed()
    X, bad, plans = lt.registered(), [], {}
    say, regions, num = say or words(), regions or load_json(REGIONS_PATH)["instructions"], lt.rules()
    text = lt.DOC.read_bytes()
    if hashlib.sha256(text[text.index("# 放完先退开（简称 S）".encode()):][:ld.DESIGN_BYTES]).hexdigest() != ld.DESIGN_SHA256:
        bad.append(("齐全", "leave.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in ld.BATCHES:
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
    n, owed, _ = counted(res)
    second = [x for x in X if x["batch"] == ld.MAIN]
    owed["逐局"], steps = len(second), Counter()
    for key, r in zip(G, res):
        steps[key[0]] += r["n"]["步"]
    gold, about = golden()
    rows = [r["row"] for key, r in zip(G, res) if key[0] == ld.MAIN]
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    R, nums, each, told, fits, gap = None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0, True, None
    if all(rows):
        R = lt.report(rows)
        other, x = recount(extra)
        nums, each = [x], [x]
        if other:
            nums, each, told, n["逐局"] = differ(R, rows, other)
            gap = other["命令差"]
        fits = bool(lt.SCALE) or all(R["tests"][i]["n"] == v for i, v in lt.PAIRS.items())
    after, _ = sealed()
    short = [f"{t}：应核 {owed[c]:,}，核了 {n[c]:,}" for c, t in COUNTS.items() if owed[c] != n[c]] + [f"{COUNTS[c]}：一样都没有核到" for c in {c for *_, cs in ITEMS for c in cs} if not n[c] and not (lt.SCALE and c in FOUND)]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", COUNTS[c]).group(1)
    say_ = lambda c: f"{n[c]:,} {unit(c)}" + (f"{COUNTS[c].split('（')[0].removeprefix('其中')}" if COUNTS[c].startswith("其中") else "")
    items = [(FULL, not by["齐全"], f"{len(X):,} 局，提交 {plans[ld.CHECK]['commit'][:7]}，问题 {by['齐全']}")]
    items += [(t, not any(by[r] for r in rules), "，".join(map(say_, counts)) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 支，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), (FAR_CMD, gap is not None and gap < 1e-9, "没有算" if gap is None else f"最多差 {gap:.1e}"), (WHOLE_, not short and fits, f"{len(COUNTS)} 样，少了的 {len(short)}；对数{'对' if fits else '不对'}"), (GOLD, gold, about), (OLDS, not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in ld.BATCHES], [[t, f"{owed[c]:,}", f"{n[c]:,}"] for c, t in COUNTS.items()]
    commit, rare = plans[ld.CHECK]["commit"], branches(rows, n)
    text = ["# 放完先退开（S）", "", f"{where}；golden {'、'.join(GOLDENS)} 对 {GOLDEN}。两批数据在 {commit[:7]}；合成检查、核对、报表在 {batch.head()[:7]}。", "", "## 核对（设计第 6 节、单子三；第 8、9 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "实际遇到几局的分支（没遇到的由合成检查盖住）：", "", *hs.table(["分支", "几局"], rare), *lt.lines(R), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["ok"], "commit": commit, "report_commit": batch.head(), "where": where, "items": plain_(items), "counts": full, "rare": rare, "report": R, "predictions": lt.predictions(R), "read": lt.reading(R), "rows": rows}
    if save:
        out = BASE / REPORT
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


def branches(rows, n):
    """少见的分支各遇到几局。"""
    A = [(r, w, a) for r in rows for w, a in r["arms"].items()]
    many = lambda f: sum(bool(f(r, w, a)) for r, w, a in A)
    return [["没退开、当步交还", many(lambda r, w, a: a["lost"])], ["满 30 步，升够 5 厘米没到目标", many(lambda r, w, a: any(v[1] == lt.KINDS[1] for v in a["leaves"]))], ["一局里离开过两次", many(lambda r, w, a: len(a["leaves"]) > 1)], ["放酒瓶到柜顶的四格，后一句本来就在区里", many(lambda r, w, a: a["home"] and r["cell"] in lt.TOPS)],
            ["后一句本来就在区里，另两格", many(lambda r, w, a: a["home"] and r["cell"] in lt.OTHERS)], ["上回正好抬完就被取消（两批）", n["正好抬完"]], *([f"{lt.WAY[w]}那支和现在整局相同", n[f"两支 整局 {w}"]] for w in (lt.LEAVE, lt.LET_GO, lt.HALF)), ["到了 980 步", many(lambda r, w, a: a["finish"] == "max_total_steps")]]


# ======================================================================
# 假批次
# ======================================================================
SMALL = {200: 10, 30: 3}                                            # 故意弄错时用缩小的规模：乙每格每支 10 个编号，甲每格 3 个；5 个起点，重抽 300 次
INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_old(job):
    """R 关着的一局旧记录，由 R 的接线造。"""
    from cerebel.evaluation import leave_synth as syn
    path, t = job
    save(path, syn.play_old(t))


def fake_new(job):
    from cerebel.evaluation import leave_synth as syn
    path, x, more, kw = job
    save(path, syn.play(syn.task_of(x), **kw), **INFO, **more)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：旧记录，封存 → 甲、乙 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import leave_synth as syn
    keep, root, said, me = BASE, Path(root), io.StringIO(), sys.modules[__name__]
    patch = [mock.patch.object(ad, "STARTS", 5 if small else ad.STARTS), mock.patch.object(lt, "DRAWS", 300 if small else lt.DRAWS), mock.patch.object(lt, "SCALE", SMALL if small else {}), mock.patch.object(lt, "OLD", str(root / "old"))]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "S"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            (root / "regions.json").write_text(json.dumps({"instructions": syn.REGIONS}))
            say, X = ({t: v for t, v in syn.syn.VEC.items()}, None), lt.registered()
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.map(fake_old, {x["old"]: (x["old"], syn.task_of(x)) for x in X if x["old"]}.values(), chunksize=1)
                mine, own = sorted(str(p) for p in (root / "old").rglob("*.npz")), root / "old.sha256"
                own.write_text("".join(f"{digest_of(p)}  {p}\n" for p in mine))
                stack.enter_context(mock.patch.object(me, "SEALS", {str(own): (len(mine), digest_of(own))}))
                for name in ld.BATCHES:
                    some = [x for x in X if x["batch"] == name]
                    pool.map(fake_new, [(BASE / x["path"], x, {"git_commit": batch.head(), "batch": name}, {}) for x in some], chunksize=2)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in some], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(some)}))
                with mock.patch.object(lt, "SCALE", SMALL if small else {0: 0}):      # 假批次里甲触发几局，和登记写的不一样
                    same = first_look(say, fresh_of([x for x in X if x["batch"] == ld.CHECK], "cpu"), syn.REGIONS, n_jobs)
            quiet = said.getvalue()
            extra = ["--regions", str(root / "regions.json"), "--many", str(SMALL[200] if small else 200), "--starts", str(ad.STARTS), "--draws", str(lt.DRAWS)]
            stack.enter_context(mock.patch.object(lt, "SCALE", SMALL if small else {0: 0}))
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, regions=syn.REGIONS, device="cpu", **kw)
            caught = spoils(ok, X) if spoil else {}                 # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / REPORT / "report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 五条判据", "## 做成：每一格、每一支", "### 整串真的成", "### 第一句留得住", "### 手回得来", "## “只松手”“抬 6 厘米”", "## 各句做成多少", "## 几步，提前结束的", "## 碰倒别的，酒瓶还站不站着", "## 每次交接：离开", "## 松手、往上、横着走", "## 手碰上层抽屉", "抽屉·碗·开炉，上层抽屉：", "瓶·等·碗炉，等着的 80 步：", "## 预测", "## 照第 7 节怎么读", "## 开销")
            fits = small or went and all(went["report"]["tests"][i]["n"] == v for i, v in lt.PAIRS.items())
            fine = same and went and fits and all(x in text for x in heads) and len(went["predictions"]) == 14 and "做成" not in quiet and "None" not in text and "nan" not in text.lower() and all(good for _, good, _ in went["items"])
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS, FAR_CMD)) + "；跑批、甲逐局核的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(dict.fromkeys(r)) or '没有抓住'}" for k, (_, r) in caught.items() if k != CLEAN)))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok, X):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import leave_synth as syn
    got, me = {}, sys.modules[__name__]
    head = lambda s: next(t for t in (*(t for t, *_ in ITEMS), FULL, EACH, NUMBERS, FAR_CMD, WHOLE_, OLDS) if s in t)[:16]
    full, olds, each, nums, count, whole, front, twin, gone, cmd, feed, start, point, null = map(head, ("齐全：照登记", "照封存清单没有变", "脚本逐局比", "报表里的每一个数", "每一条都核全了", "甲 1.", "甲 2.", "乙 3.", "4. z0", "4、5. 松手", "喂的五样", "随机流：", "控制器收到的目标", "空值只在"))
    find = lambda b, c, w, i=0: [x for x in X if (x["batch"], x["cell"], x["way"]) == (b, c, w)][i]
    A, B, C, D, E = find("main", "top_1", "leave", 1), find("main", "top_1", "now", 1), find("check", "chain_2_1", "leave", 1), find("check", "wait_1", "leave"), find("main", "drawer_8", "leave", 2)
    a, b, c, d, e = (BASE / x["path"] for x in (A, B, C, D, E))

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
    ghost = BASE / "main/steps/top_1_leave_ep900.npz"
    attempt("多跑了一局", [plan], lambda: (save(ghost, hs.load(a)), rewrite(plan, lambda x: x["tasks"].append({"file": f"steps/{ghost.name}"}))[1]()), by=full, made=[ghost])
    attempt("没有提交干净", *record(a, meta(lambda m: m.update(git_dirty=True))), by=full)
    attempt("两批不在同一个提交上", *rewrite(plan, lambda x: x.update(commit="别的")), by=full)
    attempt("种子差一个", *record(b, meta(lambda m: m.update(seed=m["seed"] + 1))), by=full)
    attempt("这一支的数不是登记的", *record(a, meta(lambda m: m["away"].update(to=0.08))), by=full)
    attempt("两支的文件换了", [a, b], lambda: (lambda x, y: (a.write_bytes(y), b.write_bytes(x)))(a.read_bytes(), b.read_bytes()), by=full)
    attempt("旧记录变了一个文件", *record(C["old"], meta(lambda m: m.update(别的=1))), by=olds)
    attempt("封存清单被换掉", [next(iter(SEALS))], lambda: Path(next(iter(SEALS))).write_text(Path(next(iter(SEALS))).read_text() + "\n"), by=olds)
    attempt("规模少算：甲只核了两局", patch=lambda: mock.patch.object(lt, "SCALE", {**lt.SCALE, 30: 2}), by=full)
    real = lt.registered
    attempt("和旧记录配错了编号", patch=lambda: mock.patch.object(lt, "registered", lambda: [dict(x, old=x["old"] and re.sub(r"ep(\d+)", lambda m: f"ep{(int(m[1]) + 1) % SMALL[30]:03d}", x["old"])) for x in real()]), by=whole)
    # 跑的时候就弄错
    for what, x, name, by in (("该抬没抬", A, "该抬没抬", gone), ("水平没锁", A, "水平没锁：一边升一边往目标走", cmd), ("松手少走一步", find("main", "top_1", "leave", 3), "松手少走一步", gone), ("放碗以后没有记成走过了", D, "放碗以后没有记成走过了", gone), ("抬高 0 时没关掉", B, "抬高 0 时没关掉", gone)):
        attempt(what, *anew(x, *syn.MUTANTS[name][0]), by=by)
    # 记录里弄错的，在整批里也要停下
    for what, p, g, by in (("甲：不该动的，状态差末位", d, nudge("state_eef_quat", (3, 1)), whole), ("甲：不该动的，空值行少了一格", d, lambda r: r["action_policy"].__setitem__((int(np.flatnonzero(r["follow_who"])[0]), 2), 0), whole), ("甲：该动的，移位以前差末位", c, nudge("state_obj_pos", (3, 2, 0)), front), ("乙：移位以前差末位", a, nudge("state_obj_pos", (3, 2, 0)), twin),
                           ("升多少记错", a, meta(lambda m: m["moves"][0].update(rise=0.09)), gone), ("喂的手差末位", a, nudge("follow_hand", (2, 1, 0)), feed), ("后来有一次采样的随机流不同", b, meta(lambda m: m["samples"][-1].update(noise=m["samples"][-2]["noise"])), start), ("控制器的点差一点", e, nudge("follow_point", (7, 1), lambda v: v + 2e-12), point), ("空值行少了一格", a, lambda r: r["action_policy"].__setitem__((int(np.flatnonzero(r["follow_who"])[0]), 2), 0), null)):
        attempt(what, *record(p, g), by=by)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (nudge("leave_z0", int(np.flatnonzero(r["leave_known"])[0]))(r), r["meta"]["feeds"][-1].update(proprio="x"))), by=feed)
    # 少核了
    one_, feeds_ = lt.one, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(lt, "one", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x["cell"] == "rack_1" else y)(one_(rec, x, *z))), by=count)
    attempt("有一格的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, b_: ([], 0) if rec["meta"].get("cell") == "top_9" else feeds_(say, rec, b_)), by=count)
    # 数法：核对记录看不出来，靠另写的脚本
    arm_ = lt.arm

    def mine(key, how, when=lambda line: True):
        def g(rec, line, x):
            y = arm_(rec, line, x)
            if when(line):
                y[key] = how(y, rec, line, x)
            return y
        return lambda: mock.patch.object(lt, "arm", g)
    attempt("整串真的成没有看末帧", patch=mine("true", lambda y, *_: y["won"]), by=each)
    attempt("整串真的成没有看报完成", patch=mine("true", lambda y, *_: y["last"]), by=each)
    attempt("酒瓶留得住没有看报没报完成", patch=mine("kept", lambda y, *_: y["held"][0]), by=each)
    attempt("手回得来没有看离多远", patch=mine("back", lambda y, rec, line, x: bool(x.checks and x.checks[0]["repositioned"])), by=each)
    attempt("碰倒漏扣了碗", patch=lambda: mock.patch.object(lt.RULES, "knocked", lambda rec, free, real=lt.RULES.knocked: real(rec, tuple(o for o in free if o != lt.BOWL))), by=each)
    attempt("升多少差 1e-6 毫米", patch=mine("leaves", lambda y, *_: [[*v[:4], v[4] and v[4] + 1e-6, *v[5:]] for v in y["leaves"]], lambda line: line["cell"] == "top_1"), by=each)
    attempt("碰着的步号当成从 1 数", patch=lambda: mock.patch.object(lt, "touching", lambda rec, body, real=lt.touching: {s - 1 for s in real(rec, body)}), by=each)
    attempt("离开以后的关节 4 读早一步", patch=mine("leaves", lambda y, rec, line, x: [[*v[:8], v[8] and v[8] + 1e-3] for v in y["leaves"]]), by=each)
    attempt("重抽表用了 R 的种子", patch=lambda: mock.patch.object(lt, "SEED_DRAW", 20271102), by=nums)
    attempt("现在减退开，减反了", patch=lambda: mock.patch.object(lt, "pairs", lambda rows, cell, key, *z, real=lt.pairs: [(s_, y, x) for s_, x, y in real(rows, cell, key, *z)]), by=nums)
    attempt("格与格没有等权", patch=lambda: mock.patch.object(lt, "spread", lambda cells, pick, real=lt.spread: real([(cells[0][0], [v for _, g in cells for v in g])], pick)), by=nums)
    attempt("第五条漏了一格", patch=lambda: mock.patch.dict(lt.TESTS, {"五": ("bump", lt.ALL[:-1])}), by=nums)
    attempt("第一条混进了抽屉那格", patch=lambda: mock.patch.dict(lt.TESTS, {"一": ("true", (*lt.TOPS, "drawer_8"))}), by=nums)
    attempt("判据判反了", patch=lambda: mock.patch.object(lt, "passes", lambda c_, i, real=lt.passes: not real(c_, i)), by=nums)
    attempt("停点的线看错", patch=lambda: mock.patch.object(lt, "STOP_LINE", 1000), by=nums)
    attempt("预测的边界看错", patch=lambda: mock.patch.dict(lt.BETS["Claude"], {"六": (None, -100, 100), "七": (None, -100, 100)}), by=nums)
    # 一局的一项、一个数差一点：另写的那边
    recount_ = recount

    def told(g):
        def h(*z):
            x, y = recount_(*z)
            g(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", h)
    line = f"top_1 leave {A['episode']}"
    attempt("重算里一局的步数差一", patch=told(lambda x: x["支"][line].__setitem__(lt.KEYS.index("steps"), x["支"][line][lt.KEYS.index("steps")] + 1)), by=each)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=each)
    attempt("重算里第一条的下界，分子差 1", patch=told(lambda x: x["数"]["S tests 一 lo"].__setitem__(0, x["数"]["S tests 一 lo"][0] + 1)), by=nums)
    attempt("重算里一个中位数差 1e-6", patch=told(lambda x: x["数"].update({"S cells top_1 leave 第 1 次交接 升 中位": x["数"]["S cells top_1 leave 第 1 次交接 升 中位"] + 1e-6})), by=nums)
    attempt("重算里命令差得多", patch=told(lambda x: x.update(命令差=1e-6)), by=FAR_CMD[:16])
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    return got


def synth():
    from cerebel.evaluation import leave_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# S：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain_(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=ld.OUT)
    parsers["run"].add_argument("batch", choices=ld.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=ld.BATCHES)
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
