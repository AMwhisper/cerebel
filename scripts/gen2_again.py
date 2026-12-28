"""半路又挪（P）的运行入口。设计、判据、登记见 docs/gen2/again.md，跑批用的数在 evaluation/again_design.py；核对那边的清单从设计原文里读（again_stats.registered）。

    python scripts/gen2_again.py synth         # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下
    python scripts/gen2_again.py run plain     # 冻结、不滑的 40 局：和 N 的原位整局逐位比，逐局照正式的核法核；有一个数不同就停
    python scripts/gen2_again.py run still     # 更新、不滑的 400 局：同上，自己认过的只比到那一次
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_again；下面几步都会核）
    python scripts/gen2_again.py run main      # 主要的：去抓第 10 步起滑，拿起来就滑，2,995 回合
    python scripts/gen2_again.py run late      # 晚的两档，3,992 回合
    python scripts/gen2_again.py verify        # 从头核，出五条和全部报表 → report/

输出在 runs/gen2_again/（--out 换目录），不覆盖已有的，不往旧目录里写；对照是 N 的边走边对，J 的只拿来对数法，都只读，用以前、用完以后各照封存清单核一遍。四批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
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
from cerebel.evaluation import again_design as gd
from cerebel.evaluation import again_stats as gt
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, THING
from cerebel.evaluation.batch import load_json

BASE, SEALS = Path(gd.OUT), dict(gd.SEALS)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_again")
ELSE = Path(__file__).with_name("gen2_again_recount.py")
FIRST = (gt.PLAIN, gt.STILL)
AFTER = {"plain": (), "still": ("plain",), "main": FIRST, "late": (*FIRST, "main")}      # 哪几批要先跑完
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
    """旧记录照三份封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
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
    if not all([first_look(x) for x in AFTER[name] if x in FIRST]):
        raise SystemExit("不滑的那两批没有核过：不能往下跑")
    if name not in FIRST and not golden_same()[0]:
        raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": gd.DESIGN_SHA256, "tasks": gd.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name not in FIRST or first_look(name))


def look_one(say, x):
    """不滑的一局，照正式的核法核 → ([哪一条], 整局相同没有, 自己认在第几步)。"""
    rec = hs.load(BASE / x["path"])
    got = gt.check(rec, x, hs.load(gt.n_path(HERE, x["instr"], x["episode"])), None)
    bad = got["bad"] + ([] if any(r == "长度" for r, _ in got["bad"]) else feeds_of(say, rec, got["x"])[0])
    return [f"［{r}］{w}" for r, w in bad], bool(got["n"]["整局"]), [v[1] for v in got["x"]["news"]] if got["x"] else []


def first_look(name, say=None, n_jobs=14):
    """plain、still：登记的第 1、4、5、6 条都在里面，每次都重新核，不存结论；只印是哪一条、几局 → 全过没有。"""
    X = [x for x in gt.registered(set()) if x["batch"] == name]
    with Pool(n_jobs) as pool:
        got = pool.map(partial(look_one, say or words()), X, chunksize=4)
    bad = [f"{x['path']}：{b[:4]}" for x, (b, *_) in zip(X, got) if b]
    print(f"{ {gt.PLAIN: '冻结、不滑', gt.STILL: '更新、不滑'}[name]}：{len(X)} 局，有问题的 {len(bad)} 局 {bad[:3] or ''}；和 N 的原位整局逐位相同 {sum(w for _, w, _ in got)} 局，自己认过的 {[(x['instr'], x['episode'], n[:3]) for x, (_, _, n) in zip(X, got) if n] or '没有'}", flush=True)
    return not bad and len(X) > 0


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import again as ag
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
        sc = ag.place(scene, t, specs[k]["goal"], t["slide"] and ag.vector(gd.source(t)))      # 滑的向量照 N 那一局登记的，中层拿不到
        log = PauseLog(sc)
        r, full = ag.run(sc, kit, t, specs[k]["text"], [s["goal"] for s in specs], scene.init_states[t["start"]], None, log)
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


def feeds_of(say, rec, x):
    import torch
    torch.set_num_threads(1)
    return gt.feeds(rec, x, torch.from_numpy(say[0][rec["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())


def formula():
    """挪的方向，照 J 登记的公式另算一遍。"""
    return 2 * np.pi * np.random.default_rng(ad.ANGLE_SEED).random((11, 400, 2, ad.TRIES))


def nowhere(job):
    """N 那一局摆不成没有。"""
    with np.load(gt.n_path(*job)) as z:
        return bool(json.loads(str(z["meta"])).get("nowhere"))


def lost_in(n_jobs=14):
    """N 摆不成的 {(场景, 指令, 编号)}，从 N 的旧记录里认。"""
    X = [(a, k, e) for a, k in gt.CELLS for e in range(gt.many_ids())]
    with Pool(n_jobs) as pool:
        return {x for x, no in zip(X, pool.map(nowhere, X, chunksize=32)) if no}


def sourced(rec, x, plan):
    """来源：这个文件该是哪一局；提交、模型。"""
    m, k, e = rec["meta"], x["instr"], x["episode"]
    want = {"arm": "A", "layout": HERE, "way": x["way"], "slide": x["slide"], "after": x["after"], "instr": k, "episode": e, "seed": ad.SEED + ad.STEP * k + e, "start": e % ad.STARTS, "scene": ad.SCENE[k], "t": None, "file": x["file"], "fixtures": "random", "start_desc": f"init_states[{e % ad.STARTS}]"}
    want |= {"batch": x["batch"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return [f"{y} 不对" for y, v in want.items() if m.get(y, "没有") != v]


def vector_of(table, other, a, k, e):
    """这一局该滑多少：照公式另算，第几个方向看 N 那一局试了几个；和 N 登记的要逐位相同 → (向量, 对不对)。"""
    p = other["meta"]["placed"]
    th = table[k, e, int(a == GOAL)][len(p["tries"]) - 1]
    v = (ad.SHIFT * np.array([np.cos(th), np.sin(th), 0.0]))[:2].tolist()
    return v, v == p["offset"]


def check_group(plans, say, table, ids):
    """同一个编号的几局：读记录、核来源，照 again_stats.check 核到底，再数成一行。遇到不过的接着核。ids：(指令, 编号, 清单里的几项)。"""
    k, e, lines = ids
    n, owed, bad, steps = Counter(), Counter(), [], Counter()
    old, brief = {}, {}
    for a in (HERE, *(a for a, kk in gt.CELLS if kk == k)):         # 旧记录：N 的，J 的（后一半是 N 那次补的）
        for who, way, p in (("N", gt.WALK, gt.n_path(a, k, e)), ("J", ALIGN, gt.align_path(a, k, e))):
            rec = hs.load(p)
            n["旧"] += 1
            bad += [("旧记录配没配对", p, y) for y in gt.matched(rec, a, way, k, e)]
            gone = rec["meta"].get("nowhere")
            brief[f"{who}_{a}"] = None if gone else gt.brief(rec)
            if who == "N":
                old[a] = None if gone else rec
    arms = {HERE: gt.arm(old[HERE])} | {gt.start_of(a): r and gt.arm(r) for a, r in old.items() if a != HERE}
    row = {"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "old": brief, "offset": {a: (1000 * np.array(r["meta"]["placed"]["offset"])).tolist() for a, r in old.items() if a != HERE and r}, "landed": [], "still": []}
    whole = True
    for x in lines:
        a, p = x["slide"], BASE / x["path"]
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            whole = False
            continue
        rec = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["batch"]])]
        vec, same = vector_of(table, old[a], a, k, e) if a else (None, True)
        bad += [] if same else [("滑", x["path"], "N 登记的向量和公式算的不同")]
        T, times = len(rec["held"]), int(rec["sampled"].sum())      # 几步、叫了几次模型，照逐步的记录数
        steps[x["batch"]] += T
        got = gt.check(rec, x, old[HERE], vec)
        n.update(got["n"])
        bad += [(rule, x["path"], y) for rule, y in got["bad"]]
        owed.update({"局": 1, "步": T, "滑": 1, "点": 1, "点 步": T, "滑以前": 1, "起点": 1, "随机流": 1, "随机流 次": min(times, int(old[HERE]["sampled"].sum())), "采样": times, "历史": times, "叫": times, "超过": 1, "没停": 1, "坏数": 1})
        if got["x"] is None:
            whole = False
            continue
        owed.update({"平移": len(gt.due(rec, got["x"], a, x["after"])[0]), "整局": not got["x"]["news"] and not gt.due(rec, got["x"], a, x["after"])[0]})
        d, many = feeds_of(say, rec, got["x"])
        n["采样"] += many
        bad += [(rule, x["path"], y) for rule, y in d]
        if x["batch"] == gt.STILL:
            row["still"] += got["x"]["news"]
        if a:
            y = arms[gt.arm_of(a, x["after"], x["way"])] = gt.arm(rec, got["x"], a)
            if a == THING and y["pieces"] == gt.PARTS and not y["robot"] and not y["other"] and y["drift"] < gt.DRIFT:
                row["landed"].append(gt.landed(rec, old[a], k))
    for a, kk in gt.CELLS:                                          # N 摆不成的：两支都没有跑，记缺
        if kk == k and old[a] is None:
            arms |= {gt.arm_of(a, t, way): None for i, t in enumerate(gt.times()[0][a]) for way, m in zip((gt.AGAIN, gt.WALK), gt.times()[2][a, i]) if e < m}
    return {"n": n, "owed": owed, "bad": bad, "steps": steps, "row": row if whole else None}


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
        p = subprocess.run([sys.executable, str(ELSE), str(BASE), "--n-root", gt.N, "--j", gt.J, *extra], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本半小时没有跑完"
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
    a, b = gt.numbers(R), other["数"]
    nums = [k for k in sorted({*a, *b}) if k not in a or k not in b or not same_value(a[k], b[k])]
    A, B, each = wt.tame(gt.steps_of(rows)), other["支"], []
    for z in sorted({*A, *B}):
        x, y = A.get(z, "没有"), B.get(z, "没有")
        if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            say = (*gt.BASE_KEYS, *gt.MINE_KEYS) if not z.startswith("旧 ") else ("success", "line", "stall")
            each += [f"{z}：{gt.KEY_SAY[c]}" for c, p, q in zip(say, x, y) if not same_value(p, q)]
        elif x != y:
            each.append(f"{z}：有没有这一支")
    return nums, each, len(b), len(B)


def cost(name, steps):
    q = [json.loads(x) for x in (BASE / name / "queue.jsonl").read_text().splitlines()]
    return [name, f"{len(load_json(BASE / name / 'plan.json')['tasks']):,}", f"{steps:,}", max(x["jobs"] for x in q), f"{sum(x['wall'] for x in q):.0f}", f"{sum(p.stat().st_size for p in (BASE / name).rglob('*')) / 1e6:.0f}"]


def refuse(items, bad):
    print("\n".join(item_table(items)), *(["有问题的（前 12 条）："] + [f"- {x}" for x in bad[:12]] if bad else []), "", "核对没有全过：停。没有写报表", sep="\n")
    return False


ITEMS = (                                                           # (核对表里一行, 收哪几条的问题, 核了多少看哪几样)
    ("1. 旧记录是该配的那一局", ("旧记录配没配对",), ("旧",)), ("2、3. 和 N 的原位同编号逐位相同，到第一件会让它们分开的事为止（滑第一段的那一步，或者更新自己先认的那一次）；从头到尾没分开过的，整局逐位相同（四批）", ("整局逐位相同", "滑以前"), ("滑以前", "整局")), ("3. 起点、随机流、采样在第几个任务步，和 N 的原位同编号逐位相同（四批）", ("起点", "随机流"), ("起点", "随机流 次")),
    ("4. 滑得对：该滑哪几步、为什么停另推；滑多少照公式另算；每次平移，以前那份 = 上一步做完的整份状态，以后那份 = 照次序加上这一段、速度清零，别的一个没动；第几步拿起来，滑的那一层和中层认的一样（四批）", ("滑",), ("滑", "平移")), ("5. 门、认、账、两帧的减数、什么时候换，从自己的状态和策略原来的命令逐列重算，逐位相同；冻结的照 N 的核法（四批）", ("门和认", "命令和账", "什么时候换、什么时候不加"), ("局", "步")), ("5. 实际送进环境的：门口抄的、记下来的、重算的逐位相同；没有超过顶满，别的五维没动（四批）", ("送进环境的",), ("局",)),
    ("6. 每一次采样喂的五样，和另拼的逐位相同（四批）", ("喂的五样",), ("采样",)), ("6. 真的历史、当前状态没有被改过：采样以前、喂的时候，叫模型以前、以后（四批）", ("真的历史、当前状态",), ("历史", "叫")), ("7. 没有一步是停着的（四批）", ("停",), ("没停",)), ("7. 策略原来的命令没有一步超过 ±1（四批）", ("策略原来的超过 ±1",), ("超过",)), ("8. 控制器收到的目标 − 0.05 × 实发的前三维 = 第一个小拍以前那个点，每一步每一轴差不到 1e-9 毫米，滑的步也算（四批）", ("控制器的点",), ("点", "点 步")), ("别的：采样在第几步，没有坏数，每个记录自己前后对得上（四批）", ("采样", "非有限数", "自己前后", "长度", "摆场景"), ("坏数",)))
FULL = "9. 齐全：照登记的清单，每个文件一个不多一个不少；四批同一个提交，没有未提交的改动；模型、种子、起点"
FAMILIAR, EACH, NUMBERS = "先拿 N、J 的旧记录对自己的数法：做成、进展小、stalled，和登记的逐个相同", "9. 另写的脚本逐局比：每一支的步号、门、滑了几段、还差多少、碰着什么，N、J 的旧记录也比", "9. 另写的脚本从原始记录重算报表里的每一个数，五条的两端是精确分数"
WHOLE_, GOLD, OLDS = "9. 每一条都核全了，一局不少；摆不成的、用不上的也数了，加起来等于全部", "1. golden 10 组不变", "1. N、J 的旧记录照封存清单没有变，用以前、用完以后各核一遍"


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、{'、'.join(gd.BATCHES)}）；对照是 {gt.N}，数法另拿 {gt.J} 对过"
    print(where, flush=True)
    before, many_sealed = sealed()
    lost = lost_in(n_jobs)
    X, bad, plans, when = gt.registered(lost), [], {}, gt.times()[0]
    if hashlib.sha256((lambda b: b[b.index("# 半路又挪（简称 P）".encode()):][:gd.DESIGN_BYTES])(gt.DOC.read_bytes())).hexdigest() != gd.DESIGN_SHA256:
        bad.append(("齐全", "again.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in gd.BATCHES:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in X if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "几批", "不在同一个提交上"))
    by_id = {(k, e): [] for k in gt.INSTR for e in range(gt.many_ids())}
    for x in X:
        by_id[x["instr"], x["episode"]].append(x)
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words(), formula()), [(*z, v) for z, v in by_id.items()], chunksize=4)
    olds = 2 * gt.many_ids() * (len(gt.INSTR) + len(gt.CELLS))
    n, owed, steps = Counter(), Counter({"旧": olds, "逐局": len([x for x in X if x["slide"]]) + olds + gt.many_ids() * (len(gt.INSTR) + len(gt.CELLS)) + sum(m for a, k, e in lost for i in range(3) for m in [sum(e < v for v in gt.times()[2][a, i])])}), Counter()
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
        mine = gt.familiar(rows)
        known = [c for c in gt.KNOWN if mine[c] != gt.KNOWN[c]]
        R = gt.report(rows, when)
        other, x = recount(extra)
        nums, each = [x], [x]
        if other:
            nums, each, told, n["逐局"] = differ(R, rows, other)
        many = {gt.AGAIN: gt.times()[2][THING, 0][0], gt.WALK: gt.FEW}
        fits = all(sum(c[f"five {w}"] for w in wt.FIVE) == (gt.many_ids() if z.endswith("start") else many[z.split()[-1]] if gt.LEVELS[0] in z else gt.FEW) for z, c in R["time"].items()) and all(sum(v["第二段"][w] for w in ("n", "只有更新拿起来过", "只有另一支拿起来过", "都没拿起来过")) == v["第一段"]["n"] for D in R["road"].values() for v in D.values()) and len(rows) == len(by_id)
    after, _ = sealed()
    short = [f"{t}：应核 {owed[x]:,}，核了 {n[x]:,}" for x, t in gt.COUNTS.items() if owed[x] != n[x]]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", gt.COUNTS[c]).group(1)
    items = [(FULL, not by["齐全"], f"{len(X):,} 局，提交 {plans[gd.BATCHES[0]]['commit'][:7]}，问题 {by['齐全']}"), (FAMILIAR, not known, f"{len(gt.KNOWN)} 组，不同的 {known or 0}")]
    items += [(t, not any(by[r] for r in rules), "，".join(f"{n[c]:,} {unit(c)}" + ("整局相同" if c == "整局" else "") for c in counts) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 支，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), (WHOLE_, not short and fits, f"{len(gt.COUNTS)} 样，少了的 {len(short)}"), (GOLD, gold, about), (OLDS, not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in gd.BATCHES], [[t, f"{owed[x]:,}", f"{n[x]:,}"] for x, t in gt.COUNTS.items()]
    gone, commit = {gt.name(a, k): sorted(e for b, kk, e in lost if (b, kk) == (a, k)) for a, k in gt.CELLS}, plans[gd.BATCHES[0]]["commit"]
    text = ["# 半路又挪（P）", "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。四批、合成检查、核对、报表都在提交 {commit[:7]} 上（报表在 {batch.head()[:7]}）。", "", "## 核对（设计第 6 节；第 10、11 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "N 摆不成、两支都不跑、不进分母的编号：" + ("；".join(f"{a} {v}" for a, v in gone.items() if v) or "没有") + "。", "", *gt.lines(R, when), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["ok"], "commit": commit, "report_commit": batch.head(), "where": where, "items": plain_(items), "counts": full, "nowhere": gone, "report": R, "predictions": gt.predictions(R), "read": gt.reading(R), "rows": rows}
    if save:
        out = BASE / REPORT
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


# ======================================================================
# 假批次
# ======================================================================
SMALL = {400: 20, 200: 10, 100: 6, 10: 3}                           # 故意弄错时用缩小的规模：每格 20 个，前 10 个两支都有，不滑的每条 6 个、3 个；10 个起点，重抽 400 次
INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "fixtures": "random"}


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_old(path, a, k, e, way):
    from cerebel.evaluation import again_synth as syn
    save(path, syn.old.__wrapped__(a, k, e, way), **INFO, start_desc=f"init_states[{e % ad.STARTS}]")


def fake_new(path, x, more, **kw):
    from cerebel.evaluation import again_synth as syn
    vec = kw.pop("vec", None)
    if x["slide"] and vec is None:
        with np.load(gt.n_path(x["slide"], x["instr"], x["episode"])) as z:
            vec = json.loads(str(z["meta"]))["placed"]["offset"]
    save(path, syn.play(syn.task_of(x), vec, **kw), **INFO, start_desc=f"init_states[{x['episode'] % ad.STARTS}]", **more)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：N、J 的旧记录，封存 → 四批 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import again_synth as syn
    keep, root, said, me = BASE, Path(root), io.StringIO(), sys.modules[__name__]
    size = lambda n: SMALL[n] if small else n
    say = ([syn.asyn.VEC[t] for t in syn.ps.TEXTS], None)
    patch = [mock.patch.object(ad, "STARTS", 10 if small else ad.STARTS), mock.patch.object(wt, "DRAWS", 400 if small else wt.DRAWS), mock.patch.object(wt, "HALF", size(200)), mock.patch.object(gt, "FEW", size(200)), mock.patch.object(gt, "SCALE", SMALL if small else {}), mock.patch.object(gt, "N", str(root / "N")), mock.patch.object(gt, "J", str(root / "J")), syn.door()]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "P"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            olds = [(f(a, k, e), a, k, e, way) for a, k in [(HERE, k) for k in gt.INSTR] + list(gt.CELLS) for e in range(size(400)) for way, f in ((gt.WALK, gt.n_path), (ALIGN, gt.align_path))]
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.starmap(fake_old, olds, chunksize=4)
                seals = {}
                for name in ("N/walk", "N/align", "J"):
                    mine = sorted(str(p) for p in (root / name).rglob("*.npz"))
                    own = root / f"{name.replace('/', '_')}.sha256"
                    own.write_text("".join(f"{digest_of(p)}  {p}\n" for p in mine))
                    seals[str(own)] = (len(mine), digest_of(own))
                stack.enter_context(mock.patch.object(me, "SEALS", seals))
                stack.enter_context(mock.patch.object(gt, "KNOWN", syn.known(pool.map(hs.load, [x[0] for x in olds], chunksize=16))))      # 假的旧记录该是多少，另写的一份定
                X = gt.registered(lost_in())
                for name in gd.BATCHES:
                    mine = [x for x in X if x["batch"] == name]
                    pool.starmap(fake_new, [(BASE / x["path"], x, {"git_commit": batch.head(), "batch": name}) for x in mine], chunksize=4)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in mine], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(mine)}))
                same = all([first_look(x, say) for x in FIRST])
            quiet = said.getvalue()
            extra = ["--starts", str(ad.STARTS), "--draws", str(wt.DRAWS), "--n", str(size(400)), "--few", str(size(200)), "--still", str(size(100)), "--doors", str(syn.SMALL), str(gd.NEXT)]
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, **kw)
            caught = spoils(ok, X) if spoil else {}                 # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / REPORT / "report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 五条", "## 照第 7 节怎么读", "## 做成：每一格", "三个时刻并排", "## 做成：每一格自己的差", "## 来没来得及", "## 路上碰着什么：更新和“一开始就挪好的 N”配对", "两支都碰过同一类的里，连着碰得最久的", "## 路上碰着什么：晚的两档，各自几局", "## 碰倒别的；目的地自己被推多远", "末帧，更新 − 冻结", "## 去抓酒瓶单列", "## 沿命令方向持续进展小的，和中间层原来的 stalled", "## 用不上的局、没做成的分四样", "## 预测", "## 开销", "没人滑的")
            R = went and went["report"]
            five = went and {w: sum(c[f"five {w}"] for z, c in R["time"].items()) for w in wt.FIVE}
            seen = went and {"认过的": len(R["still"]), "滑得不一样的": len(R["uneven"]), "进展小": sum(c["line"] for c in R["time"].values()), "stalled": sum(c["stall"] for c in R["time"].values()), "摆不成的格": sum(bool(v) for v in went["nowhere"].values()), **{f"门 {w}": sum(c.get(f"door {w}", 0) for c in R["time"].values()) for w in gt.WHY_SHUT[:3]}}
            fine = same and went and all(x in text for x in heads) and len(went["predictions"]) == 14 and "做成" not in quiet and "没有记" in text and "nan" not in text.lower() and all(five.values()) and all(seen.values()) and all(good for _, good, _ in went["items"])
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS)) + f"；五类 {five}；{seen}；跑批、逐局核的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '没有')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok, X):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import again_synth as syn
    got, me = {}, sys.modules[__name__]
    head = lambda s: next(t for t in (*(t for t, *_ in ITEMS), FULL, FAMILIAR, EACH, NUMBERS, WHOLE_, OLDS) if s in t)[:12]
    full, olds, known, each, nums, count, source = map(head, ("9. 齐全", "照封存清单没有变", "对自己的数法", "逐局比", "报表里的每一个数", "每一条都核全了", "该配的那一局"))
    before, slid, gate, sent, fed, real, start, still_, big, point, other = map(head, ("到第一件会让它们分开", "滑得对", "门、认、账", "实际送进环境的", "喂的五样", "真的历史", "起点、随机流", "停着的（四批）", "超过 ±1", "第一个小拍以前那个点", "没有坏数"))
    find = lambda batch_, a, k, e, way, i=0: next(x for x in X if (x["batch"], x["slide"], x["instr"], x["episode"], x["way"]) == (batch_, a, k, e, way) and (a is None or x["level"] == i))
    A, F = find("main", THING, 1, 3, gt.AGAIN), find("main", GOAL, 9, 3, gt.WALK)
    a, f, late = BASE / A["path"], BASE / F["path"], BASE / find("late", GOAL, 9, 3, gt.AGAIN, 1)["path"]
    calm, quiet = BASE / find("plain", None, 9, 2, gt.WALK)["path"], BASE / find("still", None, 1, 3, gt.AGAIN)["path"]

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
    attempt("清单少一局，文件也少", [BASE / "main/plan.json", a], lambda: (a.unlink(), rewrite(BASE / "main/plan.json", lambda x: x.update(tasks=[t for t in x["tasks"] if t["file"] != A["file"]]))[1]()), by=full)
    attempt("没有提交干净", *record(a, meta(lambda m: m.update(git_dirty=True))), by=full)
    attempt("几批不在同一个提交上", *rewrite(BASE / "late/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("种子差一个", *record(f, meta(lambda m: m.update(seed=m["seed"] + 1))), by=full)
    attempt("第几步以后起滑，记错了", *record(late, meta(lambda m: m.update(after=0))), by=full)
    ghost = BASE / "main/steps/grab10_again_i01_ep017.npz"          # N 摆不成的
    attempt("摆不成的编号也跑了，没有记缺", [BASE / "main/plan.json"], lambda: (save(ghost, hs.load(a)), rewrite(BASE / "main/plan.json", lambda x: x["tasks"].append({"file": f"steps/{ghost.name}"}))[1]()), by=full, made=[ghost])
    attempt("摆不成的少认了一个", patch=lambda: mock.patch.object(me, "lost_in", lambda n=14, real=lost_in: set(sorted(real(n))[1:])), by=full)
    for what, p in (("N 的边走边对", gt.n_path(THING, 1, 3)), ("N 补的对准", gt.align_path(THING, 1, gt.FEW + 1)), ("J 的", gt.align_path(HERE, 9, 1))):
        attempt(f"旧记录变了一个文件，{what}", *record(p, meta(lambda m: m.update(别的=1))), by=olds)
    attempt("封存清单被换掉", [next(iter(SEALS))], lambda: Path(next(iter(SEALS))).write_text(Path(next(iter(SEALS))).read_text() + "\n"), by=olds)
    # 配对
    paths, gone = gt.n_path, lost_in()

    @contextlib.contextmanager
    def paired(which, blind):
        """N 的某一种场景，前一半配成下一个编号的。blind：核来源的也没看出来。"""
        with mock.patch.object(gt, "n_path", lambda a, k, e: paths(a, k, (e + 1) % gt.FEW if a == which and e < gt.FEW else e)), mock.patch.object(gt, "matched", (lambda *z: []) if blind else gt.matched), mock.patch.object(me, "lost_in", lambda n=14: gone):
            yield
    attempt("N 的原位配错了编号", patch=lambda: paired(HERE, False), by=source)
    attempt("N 的原位配错了编号，核来源的也没看出来", patch=lambda: paired(HERE, True), by=before)
    attempt("一开始就挪好的配错了编号，核来源的也没看出来", patch=lambda: paired(GOAL, True), by=slid)
    # 跑的时候就弄错
    turned = [0.0, 0.05]
    attempt("滑的向量拿了别的编号的", *again(A, vec=turned), by=slid)
    attempt("冻结的其实是更新跑的", *again(F, how=syn.mutant(('(cls if task["way"] == AGAIN else wk.Walk)', "cls"), ('tap.mid.heard() if task["way"] == AGAIN else None', "None"))), by=gate)
    attempt("更新的没关门", *again(A, how=syn.mutant((syn.GRAB_DOOR, "if False:"))), by=gate)
    # 记录里弄错的，在整批里也要停下
    for what, p, g, by in (("平移以后差末位", a, nudge("slide_after", (3, 10)), slid), ("控制器的点差 2e-9 毫米", f, nudge("again_point", (7, 1), lambda v: v + 2e-12), point), ("认的在哪差末位", a, nudge("again_seen", (12, 0)), gate), ("账差末位", late, nudge("walk_S", (9, 1)), gate), ("门口抄的差末位", a, nudge("walk_sent", (5, 0)), sent), ("滑以前的状态差末位", f, nudge("state_eef_quat", (3, 1)), before), ("冻结、不滑的有一局差末位", calm, nudge("state_eef_pos", (-1, 0)), before), ("更新、不滑的，meta 多了一项", quiet, meta(lambda m: m.update(别的=1)), before), ("喂的差末位", late, nudge("fed_things", (2, 1, 0, 0)), fed), ("叫模型以后真的历史变了", a, meta(lambda m: m["calls"][-1].update({"hist after": "x"})), real),
                           ("起点，爪子的内部目标", f, nudge("gripper_action_start", (0,)), start), ("后来有一次采样的随机流不同", a, meta(lambda m: m["samples"][-1].update(noise="x")), start), ("有一步记成停着的", a, nudge("held", 30, lambda v: 1), still_), ("策略原来的有一步超过 1", f, nudge("walk_raw", (-1, 0), lambda v: np.float32(1.01)), big), ("账里有坏数", late, nudge("again_aim", (-1, 0), lambda v: np.nan), other)):
        attempt(what, *record(p, g), by=by)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (nudge("walk_B", (3, 0))(r), r["meta"]["feeds"][-1].update(proprio="x"))), by=fed)
    # 少核了
    check_, feeds_ = gt.check, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(gt, "check", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x["instr"] == 7 else y)(check_(rec, x, *z))), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, x: ([], 0) if rec["meta"]["episode"] == 3 else feeds_(say, rec, x)), by=count)
    # 数法：核对记录看不出来，靠旧数、靠另写的脚本
    table = dict(syn.COUNT_FAULTS)
    for what, by in (("进展小：把停着的步算进窗", each), ("进展小：连着 19 个窗就报", each), ("还差多少取命令执行以后", each), ("滑着的时候也算到", each), ("目的地被推多远没有减掉滑的", each), ("关门时滑了几段少数一段", each), ("连着碰几步多数一步", each), ("碰着机器人的算成碰着别的", each), ("第三条拿 N 的原位去比", nums), ("第四条配成了冻结", nums), ("摆不成的编号进了分母", nums), ("最久的只按更新那支排", nums), ("五类重着数", nums), ("两支滑得不一样的，只看从第几步起", nums)):
        attempt(what, patch=table[what], by=by)
    attempt("三个时刻并排，主要的那一档用了全部编号", patch=lambda: mock.patch.object(gt, "won_table", lambda rows, when, real=gt.won_table: (lambda W: {c: {z: dict(v, n=x[z.removesuffix(" 前")]["n"], won=x[z.removesuffix(" 前")]["won"]) if z == "主要的 更新 前" else v for z, v in x.items()} for c, x in W.items()})(real(rows, when))), by=nums)
    attempt("重抽表用了 N 的种子", patch=lambda: mock.patch.object(gt, "SEED_DRAW", wt.SEED_DRAW), by=nums)
    attempt("格与格没有等权", patch=dict(syn.ws.COUNT_FAULTS)["格与格没有等权"], by=nums)
    attempt("判据判反了", patch=lambda: mock.patch.object(gt, "passes", lambda c, i, real=gt.passes: not real(c, i)), by=nums)
    attempt("登记的旧数差一个", patch=lambda: mock.patch.dict(gt.KNOWN, {"进展小": (gt.KNOWN["进展小"][0] + 1, gt.KNOWN["进展小"][1])}), by=known)
    # 一局的一项、一个数差一点：主程序这边、另写的那边各来一次
    recount_, arm_ = recount, gt.arm

    def told(f):
        def g(*z):
            x, y = recount_(*z)
            f(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", g)

    def mine(key, how):
        def f(rec, x=None, a=None):
            y = arm_(rec, x, a)
            if a == THING and (rec["meta"]["instr"], rec["meta"]["episode"], rec["meta"]["way"], rec["meta"]["after"]) == (1, 3, gt.AGAIN, 10):
                y[key] = how(y[key])
            return y
        return lambda: mock.patch.object(gt, "arm", f)
    plus = lambda v: 1 if v is None else v + 1
    line, order = "thing10_again #1 3", [*gt.BASE_KEYS, *gt.MINE_KEYS]
    bump = lambda c, how: lambda x: x["支"][line].__setitem__(order.index(c), how(x["支"][line][order.index(c)]))
    attempt("主程序里一局认了几次差一", patch=mine("news", plus), by=each)
    attempt("主程序里一局碰着的多了一样", patch=mine("one", lambda v: [*v, "炉子"]), by=each)
    attempt("主程序里一局第几步到差一步", patch=mine("arrive", plus), by=each)
    attempt("重算里一局还差多少差 1e-6 毫米", patch=told(bump("lag", lambda v: v + 1e-6)), by=each)
    attempt("重算里一局门的步差一", patch=told(bump("door", lambda v: [v[0] + 1, v[1]])), by=each)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=each)
    attempt("重算里第一条的下界，分子差 1", patch=told(lambda x: x["数"]["P tests 一 lo"].__setitem__(0, x["数"]["P tests 一 lo"][0] + 1)), by=nums)
    attempt("重算里一个中位数差 1e-6", patch=told(lambda x: x["数"].update({"P time thing #1 主要的 again lag mid": x["数"]["P time thing #1 主要的 again lag mid"] + 1e-6})), by=nums)
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    return got


def synth():
    from cerebel.evaluation import again_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# P：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain_(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=gd.OUT)
    parsers["run"].add_argument("batch", choices=gd.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=gd.BATCHES)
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
