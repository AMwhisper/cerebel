"""上层直接指挥（U）的运行入口。设计、判据、登记见 docs/gen2/upper_direct.md，跑批用的清单在 evaluation/upper_plan.py；核对那边的清单从设计原文、登记里读（upper_stats.registered）。

    python scripts/gen2_upper.py synth              # 合成检查；假批次从头走完三关、报表，再故意弄错，核对都要停下。不用显卡，不联网
    python scripts/gen2_upper.py speed              # 提速 80 局：A 画、A 不画、B 不画、B 画；两道都过才换成不画，写进 speed/decision.json
    python scripts/gen2_upper.py run wire → wired → run scripts        # 关一：接线核对先单独核过，才跑照剧本的
    python scripts/gen2_upper.py probe              # 叫一次模型，核 key
    python scripts/gen2_upper.py run first|talks|again2|replay2        # 关二：先插话八种的 0 号，再别的，补连不上的，重放
    python scripts/gen2_upper.py run pairs0|rest|again3|replay3        # 关三
    python scripts/gen2_upper.py gate 1|2|3         # 这一关核对全过了没有，条过没过：只回一个过没过
    python scripts/gen2_upper.py verify --gates 3   # 从头核，出报表 → report/
    python scripts/gen2_upper.py till [--lift 为什么]                   # 看账；人查清以后放开因为鉴权、额度、模型名停住的
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_upper/<哪一次>，动手以前、登记、代码各录一次）

输出在 runs/gen2_upper/（--out 换目录），不覆盖已有的；旧记录只读，用以前、用完以后各照封存清单核一遍。都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
核对全过以前不露成败，三关都完以前只说过没过。API key 只由 openai 库从环境变量 OPENAI_API_KEY 读，不打印、不记。
"""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH, ROOT, Config
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import upper_plan as plan
from cerebel.evaluation import upper_stats as us
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.batch import load_json

BASE, SEALS = Path(plan.OUT), dict(plan.SEAL)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", [f"runs/refactor_golden/gen2_upper/{x}" for x in ("before", "registered", "code", "code2")]
ELSE = Path(__file__).with_name("gen2_upper_recount.py")
REPORT = "report"
JOBS, LEAST_GB = 12, 6.0                                            # 几个进程（登记是 14，第一次跑接线可用内存掉到 6.4 GB，减到 12，各段一样）；可用内存剩不到多少就停下来减进程
NEEDS = {"wire": (), "scripts": ("wired",), "first": ("gate1", "probe"), "talks": ("first",), "again2": ("talks",), "replay2": ("again2",), "pairs0": ("gate2",), "rest": ("pairs0",), "again3": ("rest",), "replay3": ("again3",)}      # 跑这一段以前，哪几样要做完
PAID = ("first", "talks", "again2", "pairs0", "rest", "again3")     # 要叫模型的
GATE = {1: ("wire", "scripts"), 2: ("first", "talks", "again2", "replay2"), 3: ("pairs0", "rest", "again3", "replay3")}
dump = lambda x: json.dumps(wt.tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain_ = lambda items: [[a, bool(b), c] for a, b, c in items]


# ======================================================================
# 跑以前
# ======================================================================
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
            if not Path(path).is_file():
                bad.append(f"{path}：没有")
                continue
            want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
            wrong, many = sum(a != b for a, b in zip(pool.map(digest_of, want, chunksize=64), want.values())), many + len(want)
            bad += [f"{path}：{x}" for x, no in (("清单自己变了", own != digest_of(path)), (f"有 {len(want)} 个，应为 {n}", len(want) != n), (f"变了或者没有的 {wrong} 个", wrong)) if no]
    return bad, many


def golden_same():
    """golden 每一次的 10 组都和 ref 逐步比 → (相同没有, 说明)。"""
    lack = [g for g in GOLDENS if not Path(g).exists()]
    if lack:
        return False, f"还没有录：{'、'.join(Path(g).name for g in lack)}"
    good, steps = 0, 0
    for g in GOLDENS:
        p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), GOLDEN, g], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
        good, steps = good + (p.returncode == 0 and sum(x.startswith("相同") for x in p.stdout.splitlines()) == 10), steps + sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return good == len(GOLDENS), f"{'、'.join(Path(g).name for g in GOLDENS)} {good} 次各 10 组相同，一共 {steps:,} 步"


def till():
    from cerebel.evaluation.upper_flow import Till
    return Till(BASE / "till")


def drawing():
    """画图开关怎么定的 → 每步要不要自动画。"""
    p = BASE / "speed/decision.json"
    if not p.exists():
        raise SystemExit("提速还没有量过：先跑 speed")
    return load_json(p)["draw"]


def file_of(part):
    return BASE / "plans" / f"{part}.json"


def finished(part):
    """这一段跑完了没有。"""
    p = file_of(part)
    return p.exists() and not [t["path"] for u in load_json(p)["units"] for t in u if not (BASE / t["path"]).exists()]


def ready(part):
    """这一段以前要做完的都做完没有。"""
    for x in NEEDS.get(part, ()):
        if x.startswith("gate"):
            p = BASE / "gates" / f"{x}.json"
            if not p.exists() or not load_json(p)["passed"]:
                raise SystemExit(f"第 {x[-1]} 关还没有过：停在这里，不往下跑")
        elif x == "wired":                                          # 接线核对要在前面核过，有一个数不同就停
            p = BASE / "gates/wired.json"
            if not p.exists() or not load_json(p)["passed"]:
                raise SystemExit("接线核对还没有核过：照剧本的一局都不跑")
        elif x == "probe":
            p = BASE / "till/probe.json"
            if not p.exists() or not load_json(p)["passed"]:
                raise SystemExit("还没有叫过一次模型核 key，或者没有核过")
        elif not finished(x):
            raise SystemExit(f"{x} 还没有跑完")


def lost(paths):
    """哪几局连不上。"""
    return [p for p in paths if hs.load(BASE / p)["meta"]["over"]["why"] in ("no_line", "upper_error")]


def units_of(part):
    if not part.startswith("again"):
        return plan.units(part)
    paths = [t["path"] for x in GATE[int(part[-1])][:2] for t in plan.tasks(x)]
    return [[t] for t in plan.sames(lost(paths), "again")]


# ======================================================================
# 钱
# ======================================================================
PER = {"G4": 4.4, "G8": 4.2, "talk": 5.0, "old": 3.2, "two": 3.3}   # 每局叫几次，照登记写死的推
OLD_USD, NEW_USD = 0.0124, 0.0200                                   # 还没有实测时每次几美元：老的照登记，新的照设计估的 1.3～2.0 美分取高的那头


def estimate():
    """登记写死的算式：已花的 + 新的还剩几次 × 新的平均每次 + 老的还剩几次 × 老的平均每次 → 美元。"""
    book = till()
    told = book.told()
    each = {}
    for r in book.paid_.values():                                   # 探活、演示的不算进平均
        each.setdefault(book.booked[r["no"]]["kind"], []).append(r["usd"] / 1e6)
    left = Counter()
    for part in ("first", "talks", "pairs0", "rest"):
        for t in plan.tasks(part):
            if not (BASE / t["path"]).exists():
                left["old" if t["arm"] == plan.OLD else "new"] += PER["old" if t["arm"] == plan.OLD else "talk" if t["talk"] else t["goal"] if t["goal"] in PER else "two"]
    mean = lambda k, other: sum(each[k]) / len(each[k]) if each.get(k) else other
    new = mean("new", NEW_USD)
    total = told["usd"] / 1e6 + left["new"] * new + left["old"] * mean("old", OLD_USD)
    return {"usd": total, "spent": told["usd"] / 1e6, "left": dict(left), "new each": new, "old each": mean("old", OLD_USD), "calls": told["calls"]}      # 都是原值：和停线比以前不许舍入


# ======================================================================
# 运行
# ======================================================================
def memory():
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1048576


def watch(part, procs, low, over):
    """每分钟记一次可用内存；剩不到 LEAST_GB 就停下自己开的进程。"""
    while not over.wait(60 if low else 0.1):
        low.append(memory())
        with open(BASE / "logs/memory.jsonl", "a") as f:
            f.write(json.dumps({"part": part, "t": round(time.time()), "gb": round(low[-1], 2)}) + "\n")
        if low[-1] < LEAST_GB:
            over.short = True
            for p in procs:
                p.terminate()
            return


def launch(part, n_jobs, draw):
    batch.need_clean()
    units, p = units_of(part), file_of(part)
    mine = {"part": part, "commit": batch.head(), "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "ema": hd.CKPT_EMA, "design_sha256": plan.DESIGN_SHA256, "draw": draw, "units": units}
    commits = {load_json(q)["commit"] for q in (BASE / "plans").glob("*.json")} if (BASE / "plans").exists() else set()
    if commits - {mine["commit"]}:
        raise SystemExit("要在同一个提交上跑：现在的提交和前面几段的不同")
    if p.exists():
        if load_json(p) != json.loads(json.dumps(mine)):
            raise SystemExit(f"{p} 与这次的提交或清单不同：不能接着跑，也不覆盖")
    else:
        batch.write_new({p: json.dumps(mine, ensure_ascii=False, indent=1)})
    paths = [t["path"] for u in units for t in u]
    gaps = lambda: sum(not (BASE / x).exists() for x in paths)
    todo, t0, start = gaps(), time.time(), memory()
    print(f"{part}：{len(paths)} 局，还差 {todo} 局；提交 {mine['commit'][:7]}；每步{'自动画图' if draw else '不自动画图'}；可用内存 {start:.1f} GB", flush=True)
    if todo and start < LEAST_GB:
        raise SystemExit("可用内存不够")
    logs, n_jobs, procs = BASE / "logs" / part, min(n_jobs, max(todo, 1)), []
    logs.mkdir(parents=True, exist_ok=True)
    for i in range(n_jobs if todo else 0):
        with open(logs / f"worker{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "worker", part, str(i), str(n_jobs), "--out", str(BASE)], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    low, over = [], threading.Event()
    over.short = False
    eye = threading.Thread(target=watch, args=(part, procs, low, over), daemon=True)
    eye.start()
    codes = [q.wait() for q in procs]
    over.set()
    eye.join()
    left = gaps()
    with open(BASE / "logs/queue.jsonl", "a") as f:
        f.write(json.dumps({"part": part, "wall": round(time.time() - t0, 1), "jobs": n_jobs, "ran": todo - left, "left": left, "codes": codes, "commit": mine["commit"], "memory_gb": round(min(low, default=start), 2), "till": till().told() if part in PAID else None}) + "\n")
    print(f"总计 {time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 局；可用内存最低 {min(low, default=start):.1f} GB" + ("，不够，停下了：减进程再接着跑" if over.short else ""), flush=True)
    return not left and not any(codes)


def run(part, n_jobs):
    needs()
    ready(part)
    if part == "wire" or part == "first":
        bad, n = sealed()
        print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
        if bad:
            raise SystemExit("旧记录变了")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录齐，或者和参考不同")
    if part in PAID:
        x = estimate()
        with open(BASE / "till/estimates.jsonl", "a") as f:
            f.write(json.dumps({"before": part, **x}) + "\n")
        print(f"花了约 {x['spent']:.3f} 美元，照写死的算式估到底约 {x['usd']:.3f} 美元", flush=True)
        if x["usd"] > plan_usd():
            raise SystemExit("估出来过了停线：停下来报，不接着跑")
        if till().told()["stops"]:
            raise SystemExit(f"账上停住了：{till().told()['stops']}")
    ok = launch(part, n_jobs, drawing())
    if part in PAID and till().told()["stops"]:
        print(f"账上停住了：{till().told()['stops']}，停下来报", flush=True)
        return False
    if part.startswith("again") and ok:
        g = int(part[-1])
        want = [t for x in GATE[g][:2] for t in plan.tasks(x)]
        still = [t["src"] for u in load_json(file_of(part))["units"] for t in u if lost([t["path"]])]
        print(f"补了一次，还连不上的 {len(still)} 局（一共 {len(want)}）", flush=True)
        if len(still) > 0.02 * len(want):
            raise SystemExit("补完还有超过 2% 连不上：停下来报")
    return ok


def plan_usd():
    return us.numbers_of()["usd"]


def worker(part, i, n):
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import upper_flow as uf
    from cerebel.evaluation import upper_run as ur
    from cerebel.evaluation.entry_rig import CARDS, UPPER, teach
    from cerebel.evaluation.memory_run import sha
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    x = load_json(file_of(part))
    units = sorted((u for u in x["units"]), key=lambda u: u[0]["scene"])[i::n]
    todo = [t for u in sorted(units, key=lambda u: u[0]["scene"]) for t in u if not (BASE / t["path"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    goals = [s["goal"] for s in specs]
    if [s["text"] for s in specs] != ur.TEXTS:
        raise SystemExit("指令与编号对不上")
    book = till() if part in PAID else None
    outlets = {k: uf.Outlet(book, k) for k in ("new", "old")} if book else {}
    scene, at = None, None
    with tempfile.TemporaryDirectory() as d:
        root = teach(d)
        memory_ = {"upper": sha(root / UPPER), **{p.stem: sha(p) for p in sorted((root / CARDS).glob("*.json"))}}
        for t in todo:
            if book is not None and book.told()["stops"]:
                raise SystemExit("账上停住了")
            t0 = time.time()
            if specs[t["instr"]]["task_id"] != t["scene"]:
                raise SystemExit("指令与编号、场景对不上")
            if at != t["scene"]:
                if scene is not None:
                    scene.close()
                scene, at = LiberoGoalScene(t["scene"], substeps=True, horizon=plan.HORIZON, draw_every_step=x["draw"]), t["scene"]
            if len(scene.init_states) != plan.STARTS:
                raise SystemExit(f"有 {len(scene.init_states)} 个起点，应为 {plan.STARTS}")
            asks = hs.load(BASE / t["src"])["meta"]["asks"] if part.startswith("replay") else None
            r, full, log = ur.play(scene, kit, root, t, scene.init_states[t["start"]], goals, outlets.get(t.get("arm")), asks)
            who = dict(info, **{**t, "part": part, "draw": x["draw"]}, goal_name=t.get("goal"), ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), began=t0, seconds=round(time.time() - t0, 2), memory=memory_, fixtures="random")
            batch.save_once(BASE / t["path"], {**log.arrays(dict(who, **{a: b for a, b in r.items() if a not in t})), **full}, i)
            print(t["path"], flush=True)                            # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


def probe():
    """叫一次模型，确认 key 能用。只印过没过、哪一类错。"""
    needs()
    batch.need_clean()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("环境变量 OPENAI_API_KEY 没有设")
    from cerebel.evaluation import upper_flow as uf
    schema = {"type": "object", "properties": {"word": {"type": "string", "enum": ["ok"]}}, "required": ["word"], "additionalProperties": False}
    a = uf.Outlet(till(), "probe").ask("Answer in the given format.", [], "Say ok.", [], schema, "probe")
    ok = a.error is None and '"ok"' in a.raw
    (BASE / "till/probe.json").write_text(json.dumps({"passed": ok, "error": a.error, "model": a.model, "seconds": a.seconds}))
    print("叫通了" if ok else f"没叫通：{a.error or '答得不对'}", "；回来的模型名", a.model, flush=True)
    return ok


# ======================================================================
# 提速
# ======================================================================
def speed(n_jobs):
    needs()
    out = BASE / "speed/decision.json"
    if out.exists():
        raise SystemExit("已经定过了，不重定")
    for part, (_, draw) in plan.SPEEDS.items():
        if not launch(part, n_jobs, draw):
            return False
    x = decide(us.speeds())
    if x["broken"]:                                                 # 照原来画的那一份自己不对，或者比的程序不对：照停
        print(f"照原来画的那一份自己没有核过：{x['broken'][:3]}，停", flush=True)
        return False
    batch.write_new({out: json.dumps(x, ensure_ascii=False, indent=1)})
    print(f"画、不画逐位{'相同' if x['same'] else '不同'}；A 画 {x['wall']['A draw']:.1f} 秒、不画 {x['wall']['A none']:.1f}，B 不画 {x['wall']['B none']:.1f}、画 {x['wall']['B draw']:.1f}；少 {100 * x['saved']:.1f}% → {'换成不画' if not x['draw'] else '照原来的画'}", flush=True)
    return True


def rule(same, wall):
    """登记写死的算式 → (省几成, 换不换成不画)。"""
    a, b = wall["A draw"], wall["B draw"]
    saved = (a + b - wall["A none"] - wall["B none"]) / (a + b)
    return saved, bool(same and wall["A none"] < a and wall["B none"] < b and saved >= 0.05)


def decide(X):
    """X：{"A draw": [清单里的一局, …], …}。先核照原来画的那一份，再逐局比，再看墙上的钟。"""
    recs = {k: [hs.load(BASE / x["path"]) for x in v] for k, v in X.items()}
    wall = {k: max((BASE / x["path"]).stat().st_mtime for x in v) - min(r["meta"]["began"] for r in recs[k]) for k, v in X.items()}
    num, nums, B, system = us.et.rules(), us.numbers_of(), us.books(), us.prompt()
    regions = load_json(REGIONS_PATH)["instructions"] if REGIONS is None else REGIONS
    fresh, broken, differ = fresh_of([x for v in X.values() for x in v], DEVICE), [], []
    for h in "AB":
        for x, a, b in zip(X[f"{h} draw"], recs[f"{h} draw"], recs[f"{h} none"]):
            g = us.one_old(a, x, nums) if x["arm"] == us.OLD else us.one(a, x, regions, num, nums, B, fresh, system)
            broken += [f"{x['path']} {y}" for y in g["bad"]]
            differ += [f"{x['path']} {y}" for y in us.alike(a, b, "", asks=True)]
    saved, no = rule(not differ, wall)
    spent = {k: {w: round(sum(r["meta"]["clock"].get(w, 0.0) for r in v), 1) for w in ("reset", "step", "render", "sample", "model", "queue")} for k, v in recs.items()}
    return {"draw": not no, "same": not differ, "different": differ[:20], "broken": broken[:20], "wall": wall, "saved": saved, "spent": spent, "commit": batch.head()}


# ======================================================================
# 核对要用的
# ======================================================================
REGIONS, DEVICE, SAYS = None, None, None                            # 假批次才换：起始区域、随机流的摘要在哪算、五样要的向量
KEPT, TAG = [None], [""]                                            # 故意弄错的时候才用：核过的几组；换了核的程序就换一个记号


def words():
    """另拼五样要的：{整句: 指令向量}、名字的向量。只读模型文件里存的，不建模型、不用显卡。"""
    import torch
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    return {t: np.asarray(v) for t, v in zip(ck["instructions"], ck["instruction_embeddings"])}, {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def digests(seeds, device):
    """{种子: 刚设成这个种子的随机流的摘要}。"""
    import torch
    return {s: us.RULES.rs.digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


class Fresh(dict):
    """不在清单里的种子：没有摘要，比的时候算不同，不报错。"""

    def __missing__(self, seed):
        return None


def fresh_of(X, device=None):
    seeds = sorted({x["seed"] + n * us.RULES.SEED_STEP for x in X if "seed" in x and x.get("arm") != us.OLD for n in range(40 if x.get("words") else 5)})      # 上层指挥的一局可以下很多句
    if device is not None:
        return Fresh(digests(seeds, device))
    with get_context("spawn").Pool(1) as one_:                      # 另起进程用显卡：这个进程后面还要 fork
        return Fresh(one_.apply(digests, (seeds, "cuda")))


def feeds_of(say, rec, b):
    import torch
    torch.set_num_threads(1)
    return us.RULES.feeds(rec, b, {t: torch.from_numpy(v) for t, v in say[0].items()}, say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config(), us.RULES.places())


def gate_of(x):
    """一局归哪一关。"""
    p = x["src"] or x["path"]
    return 1 if p.startswith("wire/") or x.get("arm") in (us.OFF, us.SCRIPT) else 2 if p.startswith("talk/") or "/G8_" in p else 3


def sourced(rec, x, p):
    """来源：这个文件该是哪一局；提交、模型、种子、起点、说法、两个开关。"""
    m = rec["meta"]
    want = {"path": x["path"], "git_commit": p["commit"], "git_dirty": False, "ckpt_sha256": p["ckpt_sha256"], "ema": p["ema"], "ema_after": p["ema"], "draw": p["draw"], "look": x["look"], "src": x["src"]}
    want |= {} if x["kind"] in ("jia", "yi") else {"goal_name": x["goal"]}      # 记录里的 goal 是逐步记录自己的：它固定看的那条谓词
    want |= {k: x[k] for k in ("arm", "instr", "scene", "episode", "seed", "start", "words", "say", "talk", "cut") if k in x and x["kind"] not in ("jia", "yi")}
    if x["kind"] in ("jia", "yi"):
        want |= {"cell": x["cell"], "episode": x["episode"]}
    elif x["arm"] != us.OLD:
        way = us.et.LOOK if x["look"] else us.et.NOW
        want |= {"fit": {"want": way, "got": way, "why": None}, "slack_failed": 0, "start_desc": f"init_states[{x['start']}]"}
    return [f"{k} 不对" for k, v in want.items() if m.get(k, "没有") != v]


COUNTS = {"局": "照剧本、上层指挥、假上层的一局，全部核对（局）", "步": "实发的，逐列另推（步）", "策略发的步": "其中策略发的（步）", "停住移位的步": "停住、等着、停满、抬手、移位的命令照公式另算（步）", "移位 次": "移位的那一行另推（次）", "离开 次": "其中离开过的（次）", "看了 次": "其中看过那一眼的（次）", "余量 行": "每一行的余量和读得到没有（行）", "读数 步": "中间层读了那两个数几次（步）",
          "报的事": "报的事、回的话照规矩另推（局）", "采样": "喂的五样，从真的状态另拼（次采样）", "历史": "真的历史、当前状态（次采样）", "点 步": "控制器用的那个点（步）", "空值 行": "整行空值（行）", "随机流 次": "随机流（次采样）", "谓词 行": "11 列谓词和原来那几列（行）",
          "甲": "甲：和 T 的旧记录比（局）", "乙": "乙：和 R 的旧记录比（局）", "乙二": "乙二：看肘开、关，没有先退开的整局相同（对）", "丙": "丙：假上层和照剧本整局相同（对）", "丙 参照": "丙：参照和正式那批的同编号整局相同（对）", "开局": "同一个目标、同一个编号几支开局相同（组）", "开局 肘": "同上，肘的两列（组）",
          "走上层的局": "上层那一层另推（局）", "问": "每次问：该不该问、能说哪几句、情形号、消息、第几步交出去（次）", "收下": "其中收下的（次）", "画面": "给的画面，第几帧（张）", "人说": "人说的，喊得住没有（句）", "丁": "丁：不联网重放整局相同，连问话、图的校验值（局）", "老的 局": "老的那支（局）", "老的 问": "其中每次问（次）", "老的 收尾 步": "收尾停住的命令照公式另算（步）", "补": "连不上补的那一次（局）", "逐局": "另写的脚本，逐局比（局）", "账": "账从头重数（次发送）"}
NEVER_OWED = {"补", "离开 次", "看了 次"}                            # 可以是 0 的
ITEMS = (                                                           # (核对表里一行, 收哪几条的问题, 核了多少看哪几样, 从第几关起)
    ("甲. 新的装配照 T 的剧本、摆法走一遍，和 T 的旧记录逐位相同；乙. 照 R 的，和 R 的旧记录逐位相同", ("和旧记录逐位相同",), ("甲", "乙"), 1), ("乙二. 别的前一句：看肘开、关，没有用到先退开的整局逐位相同，用到的比到那一步", ("乙二",), ("乙二",), 1), ("丙. 假上层马上答，和照剧本的整局逐位相同，连收尾；参照和正式那批的同编号也相同", ("丙",), ("丙", "丙 参照"), 1),
    ("1. 同一个目标、同一个编号的几支，开局逐位相同", ("开局",), ("开局", "开局 肘"), 1),
    ("3. 每一步是谁发的，用的是第几口的第几个，从整口动作、状态、说的话正着推", ("谁发的",), ("局", "步", "策略发的步"), 1), ("3. 停住、等着、停满、抬手、移位的命令，照公式另算，逐位相同", ("停住、移位的命令",), ("停住移位的步",), 1), ("3. 看没看那一眼、走没走、为什么走完，每次移位那一行，从状态另推", ("那一眼", "离开"), ("移位 次", "离开 次", "看了 次"), 1), ("3. 余量和关节 4 另算的逐位相同；中间层只在那一眼的那一步读", ("肘的两个数", "读了几次"), ("余量 行", "读数 步"), 1),
    ("3. 手的状态、停的第几步，另推", ("手和停住",), ("局",), 1), ("3. 报的事、回的话、下达的，次序和内容，照规矩另推", ("报的事", "回的话"), ("报的事",), 1), ("3. 实发的、策略原来的，逐位相同；没有超过 ±1；空值只在该在的行；没有账，不滑", ("实发的", "策略原来的超过 ±1", "空值", "账", "滑"), ("步", "空值 行"), 1), ("3. 喂的五样从真的状态另拼，逐位相同；真的历史没有被改过；随机流；控制器的点；谓词", ("喂的五样", "真的历史、当前状态", "随机流", "控制器的点", "谓词"), ("采样", "历史", "随机流 次", "点 步", "谓词 行"), 1),
    ("收尾：为什么结束、第几步结束、从第几步起停在原地、走几步", ("收尾",), ("局",), 1), ("4. 每次问上层：该不该问、能说哪几句、情形号、给了哪些消息、给的画面，另推逐次相同", ("该不该问", "能说哪几句", "情形号", "给了哪些消息", "给的画面", "给上层的提示词"), ("走上层的局", "问", "画面"), 1), ("4. 第几步交出去、收不收、为什么不收，另推逐次相同；L 和量的秒数对得上", ("哪一步交出去", "收不收"), ("问", "收下"), 1),
    ("5. 每一句说出口的都在当时能说的里面，给人的话一句不多；人开口在哪一步按的停、人什么时候说的，另推相同", ("说出口的", "人开口先停", "人什么时候说"), ("走上层的局", "人说"), 1), ("5. 上层说的，中间层挡下来的 0 句", ("挡下来的",), ("走上层的局",), 1), ("丁. 拿存下的答复和 L 不联网重放，整局逐位相同，问话的文字、图的校验值也相同", ("丁",), ("丁",), 2), ("别的：每一列的长度", ("长度",), ("局",), 1))
FULL, EACH, NUMBERS, FAR, WHOLE_, MONEY, GOLD, OLDS = "1. 齐全：照登记的清单，每个文件一个不多一个不少；同一个提交，没有未提交的改动；模型、种子、起点、说法、两个开关、模型名", "7. 另写的脚本逐局比：每一局的每一项", "7. 另写的脚本从原始记录重算报表里的每一个数，判据的两端是精确分数", "7. 另写的脚本：停住、等着、停满、抬手的命令照公式另算，差不到 1e-9", "每一条都核全了，应该核到的没有一样是 0；对数对", "账：另写的脚本逐行重数，次数、用量、估价和报表一样，没有重号；每次问都在账上", "2. golden 每次 10 组不变", "2. 旧记录照封存清单没有变，用以前、用完以后各核一遍"


def check_group(plans, say, regions, fresh, fixed, group):
    """同一个目标、同一个编号的几局（几支、参照、重放、补的）放在一起核 → {n, owed, bad, rows}。遇到不过的接着核。"""
    num, nums, B, system = fixed
    n, owed, bad, recs, rows, tales = Counter(), Counter(), [], {}, {}, {}
    for x in group:
        p = BASE / x["path"]
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        rec = recs[x["path"]] = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, x, plans[x["path"]])]
        if x["kind"] in ("jia", "yi"):
            k = "甲" if x["kind"] == "jia" else "乙"
            owed[k] += 1
            n[k] += 1
            bad += [(r, x["path"], y) for r, y in us.as_old(rec, hs.load(x["old"]))]
            continue
        if x["arm"] == us.OLD:
            owed.update({"老的 局": 1, "老的 问": len(rec["meta"]["asks"]), "老的 收尾 步": nums["tail"]})
            g = us.one_old(rec, x, nums) | {"x": None, "b": None, "loose": []}
        else:
            g = us.one(rec, x, regions, num, nums, B, fresh, system)
            T = len(rec["action_cmd"])
            mine = int(np.isfinite(rec["action_policy"]).all(1).sum())
            owed.update({"局": 1, "报的事": 1, "步": T, "策略发的步": mine, "停住移位的步": T - mine, "点 步": T, "空值 行": T - mine, "采样": int(rec["sampled"].sum()), "历史": int(rec["sampled"].sum()), "随机流 次": int(rec["sampled"].sum()), "余量 行": T + 1, "读数 步": T, "谓词 行": T + 1, "移位 次": len(rec["meta"]["moves"]), "离开 次": sum(v["left"] for v in rec["meta"]["moves"]), "看了 次": sum(bool(v.get("glance")) for v in rec["meta"]["moves"])})
            A = rec["meta"].get("asks")
            if A is not None:
                owed.update({"走上层的局": 1, "问": len(A), "收下": sum(a["fate"] == "taken" for a in A), "画面": sum(len(a["frames"]) for a in A), "人说": sum(h["who"] == "人" for h in rec["meta"]["heard"])})
            if g["b"] is not None:
                d, many = feeds_of(say, rec, g["b"])
                g["bad"] = g["bad"] + d
                g["n"]["采样"] += many
        n.update({k: v for k, v in g["n"].items() if k in COUNTS})
        bad += [(r, x["path"], y) for r, y in g["bad"]]
        tales[x["path"]] = g
        if g["x"] is not None or x["arm"] == us.OLD:
            rows[x["path"]] = us.row_of(rec, x, g["x"], dict(B, nums=nums), g["loose"])
            rows[x["path"]]["scene"] = x["scene"]
    main = [x for x in group if x["path"].startswith("main/") and x["path"] in recs]
    if len(main) > 1:
        owed["开局"] += 1
        n["开局"] += 1
        bad += [("开局", x["path"], "和同编号的别的支不同") for x in main if us.start_of(recs[x["path"]]) != us.start_of(recs[main[0]["path"]])]
        arm = [x for x in main if x["arm"] != us.OLD]
        if len(arm) > 1:
            owed["开局 肘"] += 1
            n["开局 肘"] += 1
            bad += [("开局", x["path"], "肘的两列和别的支不同") for x in arm if any(recs[x["path"]][k][0].tobytes() != recs[arm[0]["path"]][k][0].tobytes() for k in us.et.ROWS)]
    by = {(x["path"].split("/")[0], x["kind"], x.get("arm")): x["path"] for x in group if x["path"] in recs}
    pair = lambda a, b: (recs[by[a]], recs[by[b]]) if a in by and b in by else None
    for k, a, b in (("丙", ("wire", "bing", us.FAKE), ("wire", "bing", us.SCRIPT)), ("丙 参照", ("wire", "bing", us.SCRIPT), ("main", "goal", us.SCRIPT))):
        if a in by:
            owed[k] += 1
        if (v := pair(a, b)) is not None:
            n[k] += 1
            bad += [(r, by[a], y) for r, y in us.alike(*v, "丙")]
    if group[0]["kind"] == "yi2":
        owed["乙二"] += 1
        if (v := pair(("wire", "yi2", us.SCRIPT), ("wire", "yi2", us.OFF))) is not None:
            n["乙二"] += 1
            bad += [(r, by["wire", "yi2", us.SCRIPT], y) for r, y in same_until(*v)]
            rows = {}
    for x in group:
        if x["path"].startswith("replay/"):
            owed["丁"] += 1
            if x["path"] in recs and x["src"] in recs:
                n["丁"] += 1
                bad += [(r, x["path"], y) for r, y in us.alike(recs[x["path"]], recs[x["src"]], "丁", asks=True)]
        elif x["path"].startswith("again/"):
            owed["补"] += 1
            n["补"] += 1
    return {"n": n, "owed": owed, "bad": bad, "rows": {k: v for k, v in rows.items() if not k.startswith(("replay/", "wire/"))}, "models": sorted({a["model"] for r in recs.values() for a in r["meta"].get("asks", []) if a.get("model")}), "sent": [(no, k, a.get("usage") or {}) for k, r in recs.items() if not k.startswith("replay/") for a in r["meta"].get("asks", []) for no in a.get("till") or ()], "left": [k for k, r in recs.items() if "/yi2/" in k and any(v["left"] for v in r["meta"]["moves"])]}


def same_until(look, off):
    """乙二的一对：没有用到先退开的整局逐位相同；用到了的，到那次移位开始以前相同。"""
    first = next((v["step"] for v in look["meta"]["moves"] if v["left"]), None)
    if first is None:
        cut = lambda r: dict({k: v for k, v in r.items() if k not in ("leave_z0", "leave_known", "leave_past", "elbow_reads")}, meta={k: ([{a: b for a, b in v.items() if a != "z0"} for v in w] if k == "moves" else w) for k, w in r["meta"].items() if k not in ("look", "fit")})
        return us.alike(cut(look), cut(off), "乙二", asks=True)
    return [("乙二", k) for k in us.FIRST if look[k][:first + 1].tobytes() != off[k][:first + 1].tobytes()] + [("乙二", k) for k in ("action_cmd", "follow_who", "follow_raw") if look[k][:first].tobytes() != off[k][:first].tobytes()]


def groups_of(X):
    out = {}
    for x in X:
        p = x["src"] or x["path"]
        k = ("talk", x["talk"], x["episode"]) if p.startswith("talk/") else ("cell", x["kind"], x["cell"], x["way"], x["episode"]) if x["kind"] in ("jia", "yi") else ("goal", x["goal"], x["episode"])
        out.setdefault(k, []).append(x)
    return out


def recount(gates, extra=()):
    """另写的脚本从原始记录重算 → (结果 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(ELSE), str(BASE), "--gates", str(gates), *extra], capture_output=True, text=True, timeout=1800)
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


def differ(R, main, talk, other):
    a, b = us.numbers(R), other["数"]
    nums = [k for k in sorted({*a, *b}) if k not in a or k not in b or not same_value(a[k], b[k])]
    A, B = wt.tame(us.steps_of(main, talk)), other["局"]
    each = [f"{z}：有没有这一局" for z in sorted({*A} ^ {*B})] + [f"{z}：{us.KEY_SAY[c]}" for z in sorted({*A} & {*B}) for c, p, q in zip(us.KEYS, A[z], B[z]) if not same_value(p, q)]
    return nums, each, len(b), len(B)


# ======================================================================
# 从头核
# ======================================================================
def checked(gates, n_jobs=JOBS):
    """到第几关为止该有的全部核一遍 → {items, bad, main, talk, …}。每一条都核完再一起看。"""
    before, many_sealed = sealed()
    X = [x for x in us.registered() if gate_of(x) <= gates]
    bad, plans, extra = [], {}, []
    for part in [p for g in range(1, gates + 1) for p in GATE[g]]:
        p = file_of(part)
        if not p.exists():
            bad.append(("齐全", part, "这一段没有跑"))
            continue
        q = load_json(p)
        plans |= {t["path"]: q for u in q["units"] for t in u}
        if part.startswith("again"):
            by = {x["path"]: x for x in X}
            extra += [dict(by[t["src"]], path=t["path"], src=t["src"]) for u in q["units"] for t in u if t["src"] in by]
    X += extra
    want = {x["path"] for x in X}
    if len(want) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    bad += [("齐全", "清单", f"跑批的清单和登记的差 {len(set(plans) ^ want)} 局")] * (set(plans) != want)
    there = {str(p.relative_to(BASE)) for d in ("main", "talk", "wire", "replay", "again") for p in (BASE / d).rglob("*.npz")}
    late = {p for p in there - want if gates < 3 and not p.startswith("wire/")}      # 后面几关已经有的，这一关不管
    bad += [("齐全", "文件", f"多出来或者少了 {len((there ^ want) - late)} 个")] * bool((there ^ want) - late)
    if len({(q["commit"], q["draw"]) for q in plans.values()}) > 1:
        bad.append(("齐全", "几段", "不在同一个提交上，或者画图的开关不同"))
    text = us.DOC.read_bytes()
    a = text.index("\n# 上层模型直接指挥新的中间层（简称 U）：设计".encode()) + 1
    if hashlib.sha256(text[a: a + plan.DESIGN_BYTES]).hexdigest() != plan.DESIGN_SHA256:
        bad.append(("齐全", "upper_direct.md", "设计原文变了"))
    X = [x for x in X if x["path"] in plans]
    regions = load_json(REGIONS_PATH)["instructions"] if REGIONS is None else REGIONS
    fixed = us.et.rules(), us.numbers_of(), us.books(), us.prompt()
    G = list(groups_of(X).values())
    do, seen = partial(check_group, plans, SAYS or words(), regions, fresh_of(X, DEVICE), fixed), KEPT[0]
    stamp = lambda g: (TAG[0], *((x["path"], (BASE / x["path"]).stat().st_mtime_ns if (BASE / x["path"]).exists() else 0, x.get("old") and Path(x["old"]).exists() and Path(x["old"]).stat().st_mtime_ns, plans[x["path"]]["commit"]) for x in g))
    with Pool(n_jobs) as pool:
        if seen is None:
            res = pool.map(do, G, chunksize=2)
        else:                                                       # 故意弄错的时候：没有动过的几局不重核
            new = [g for g in G if stamp(g) not in seen]
            seen.update(zip(map(stamp, new), pool.map(do, new, chunksize=2)))
            res = [copy.deepcopy(seen[stamp(g)]) for g in G]
    bad += [b for r in res for b in r["bad"]]
    n, owed = sum((r["n"] for r in res), Counter()), sum((r["owed"] for r in res), Counter())
    models = sorted({m for r in res for m in r["models"]})
    bad += [("齐全", "模型名", f"回来过 {len(models)} 种")] * (len(models) > 1)
    rows = {k: v for r in res for k, v in r["rows"].items()}
    final = {}
    for k, v in rows.items():                                       # 连不上、补过的，用补的那一份
        if not k.startswith("again/"):
            final[k] = swapped(v, rows.get("again/" + k.replace("/steps/", "_")))
    main, talk = {}, {}
    for x in X:
        if x["path"] in final and x["src"] is None:
            (talk if x["talk"] else main)[(x["talk"], x["episode"]) if x["talk"] else (x["goal"], x["arm"], x["episode"])] = final[x["path"]]
    main = {k: main[k] for k in sorted(main, key=lambda k: (k[0], ("off", "script", "new", "old").index(k[1]), k[2]))}
    return {"bad": bad, "n": n, "owed": owed, "main": main, "talk": dict(sorted(talk.items())), "X": X, "sealed": (before, many_sealed), "models": models, "sent": [v for r in res for v in r["sent"]], "left": [k for r in res for k in r["left"]], "plans": plans}


def on_the_books(sent, book):
    """记录里每次发送用的号，都在账上，是这一局占的，没有两次用同一个号；拿到的用量也一样 → 问题。sent：[(号, 哪一局, 用量)]。"""
    book.told()
    twice = len(sent) - len({no for no, *_ in sent})
    alien = sum(book.booked.get(no, {}).get("tag") != path for no, path, _ in sent)
    last = {}
    for no, path, used in sent:                                     # 一次问话重试过的，用量是最后那次的
        last[path, tuple(sorted(used.items()))] = no
    wrong = sum(bool(used) and no in book.paid_ and no == last[path, tuple(sorted(used.items()))] and any(book.paid_[no].get(k) != v for k, v in used.items()) for no, path, used in sent)
    return [f"{what} {n} 个" for what, n in (("两次用了同一个号的", twice), ("账上没有、或者不是这一局占的", alien), ("用量和账上不同的", wrong)) if n]


def swapped(first, second):
    """连不上、补过的，用补的那一份；两份都留着。"""
    return second if first["lost"] and second is not None else first


def table_of(C, gates, golden, extra=()):
    """核对表。→ (items, R 或 None, 少核的, 不同的)。"""
    bad, n, owed, (before, many) = C["bad"], C["n"], C["owed"], C["sealed"]
    R, nums, each, told, gap, money = None, ["有的局不齐，没有算"], ["有的局不齐，没有比"], 0, None, ["没有算"]
    want = {(x["goal"], x["arm"], x["episode"]) for x in C["X"] if x["src"] is None and x["path"].startswith("main/")}
    owed["逐局"] = len(want) + sum(x["src"] is None and x.get("talk") is not None for x in C["X"])
    book = till().told()
    owed["账"] = book["calls"] if gates > 1 else 0
    if want == set(C["main"]) and len(C["main"]) + len(C["talk"]) == owed["逐局"]:
        R = us.report(C["main"], C["talk"], gates)
        other, why = recount(gates, extra)
        nums, each, money = [why], [why], [why]
        if other:
            nums, each, told, n["逐局"] = differ(R, C["main"], C["talk"], other)
            gap, two = other["命令差"], other["账"]
            money = [k for k in two if two[k] != book[k]] + on_the_books(C["sent"], till())
            n["账"] = two["calls"] if gates > 1 else 0
    after, _ = sealed()
    gold, about = golden()
    mine = [i for i in ITEMS if i[3] <= gates]
    used = {c for *_, cs, _ in mine for c in cs} | {"逐局"} | ({"账"} if gates > 1 else set()) | ({"老的 局", "老的 问", "老的 收尾 步"} if gates > 2 else set())
    short = [f"{t}：应核 {owed[c]:,}，核了 {n[c]:,}" for c, t in COUNTS.items() if owed[c] != n[c]] + [f"{COUNTS[c]}：一样都没有核到" for c in sorted(used - NEVER_OWED) if not n[c]]
    fits = bool(us.SCALE) or R is None or all(all(v["n"] == us.TESTS[i][4] for v in c["each"].values()) for i, c in R["tests"].items())
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", COUNTS[c]).group(1)
    items = [(FULL, not by["齐全"], f"{len(C['X']):,} 局，问题 {by['齐全']}；模型 {'、'.join(C['models']) or '没有叫'}")]
    items += [(t, not any(by[r] for r in rules), "，".join(f"{c} {n[c]:,}" + ("" if c.endswith(unit(c)) else f" {unit(c)}") for c in cs) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, cs, _ in mine]
    items += [(EACH, not each, f"{n['逐局']:,} 局，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{told:,} 个数，不同 {len(nums)}"), (FAR, gap is not None and gap < 1e-9, "没有算" if gap is None else f"最多差 {gap:.1e}"), (MONEY, not money, f"发了 {book['calls']:,} 次，不同 {len(money)}"), (WHOLE_, not short and fits, f"{len(COUNTS)} 样，少了的 {len(short)}；对数{'对' if fits else '不对'}"), (GOLD, gold, about), (OLDS, not before and not after, f"{many:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, *_ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    return items, R, [*before, *after, *short, *each, *nums, *money, *(f"［{r}］{c} {p}" for r, c, p in bad)]


def refuse(items, wrong):
    print("\n".join(item_table(items)), *(["有问题的（前 12 条）："] + [f"- {x}" for x in wrong[:12]] if wrong else []), "", "核对没有全过：停。没有写报表", sep="\n")
    return False


def wired(n_jobs=JOBS):
    """接线核对单独核一遍，在照剧本那几批以前：甲、乙、乙二、丙，连同这几批自己的逐步核对。只印哪一条、几局 → 过没过。"""
    needs()
    batch.need_clean()
    if not finished("wire"):
        raise SystemExit("wire 还没有跑完")
    X, q = [x for x in us.registered() if x["path"].startswith("wire/")], load_json(file_of("wire"))
    plans = {t["path"]: q for u in q["units"] for t in u}
    there = {str(p.relative_to(BASE)) for p in (BASE / "wire").rglob("*.npz")}
    bad = [("齐全", "wire", "清单或者文件和登记的不同")] * (set(plans) != {x["path"] for x in X} or there != set(plans))
    fixed = us.et.rules(), us.numbers_of(), us.books(), us.prompt()
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, SAYS or words(), load_json(REGIONS_PATH)["instructions"] if REGIONS is None else REGIONS, fresh_of(X, DEVICE), fixed), list(groups_of([x for x in X if x["path"] in plans]).values()), chunksize=2)
    bad += [b for r in res for b in r["bad"]]
    n, owed = sum((r["n"] for r in res), Counter()), sum((r["owed"] for r in res), Counter())
    short = [f"{COUNTS[k]}：应核 {owed[k]:,}，核了 {n[k]:,}" for k in owed if owed[k] != n[k] and k != "丙 参照"] + [f"{COUNTS[k]}：一样都没有核到" for k in ("甲", "乙", "乙二", "丙") if not n[k]]      # 参照和正式那批比，要等正式那批
    left, ok = [k for r in res for k in r["left"]], not bad and not short
    print(f"接线核对：{len(X)} 局；甲 {n['甲']} 局，乙 {n['乙']} 局，乙二 {n['乙二']} 对，丙 {n['丙']} 对，另推 {n['步']:,} 步；乙二里用到先退开的 {len(left)} 局 {left[:8] or ''}；不过的 {len({b[1] for b in bad})} 局 {dict(Counter(b[0] for b in bad)) or ''}{'；少核了：' + '；'.join(short) if short else ''} → {'过' if ok else '没过，停在这里'}", flush=True)
    for r, p, w in bad[:6]:
        print(f"- ［{r}］{p} {w}", flush=True)
    if ok:
        batch.write_new({BASE / "gates/wired.json": json.dumps({"passed": True, "commit": batch.head(), "counts": {k: n[k] for k in ("甲", "乙", "乙二", "丙", "步")}, "left": left}, ensure_ascii=False)})
    return ok


def gate(g, n_jobs=JOBS, golden=golden_same, extra=()):
    """这一关：核对全过，再算这一关的条，只回一个过没过。"""
    needs()
    batch.need_clean()
    for x in GATE[g]:
        if not finished(x):
            raise SystemExit(f"{x} 还没有跑完")
    items, R, wrong = table_of(checked(g, n_jobs), g, golden, extra)
    if not all(ok for _, ok, _ in items):
        return refuse(items, wrong)
    ok = us.gate(g, R)
    batch.write_new({BASE / "gates" / f"gate{g}.json": json.dumps({"passed": ok, "commit": batch.head(), "items": plain_(items)}, ensure_ascii=False, indent=1)})
    print(f"第 {g} 关：核对 {len(items)} 条全过；这一关{'过' if ok else '没过，停在这里'}", flush=True)
    return ok


def verify(gates, n_jobs=JOBS, golden=golden_same, extra=(), save=True):
    """→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    C = checked(gates, n_jobs)
    items, R, wrong = table_of(C, gates, golden, extra)
    if not all(ok for _, ok, _ in items):
        return refuse(items, wrong)
    done = sum((BASE / "gates" / f"gate{g}.json").exists() for g in range(1, gates + 1))
    commit, book = next(iter(C["plans"].values()))["commit"], till().told()
    queue = [json.loads(x) for x in (BASE / "logs/queue.jsonl").read_text().splitlines()] if (BASE / "logs/queue.jsonl").exists() else []
    saved = book["cached"] * (8 - 0.4) / 1e6                        # 估的时候都照 8 美元，命中缓存的真价 0.4
    use = [[q["part"], q["ran"], q["jobs"], f"{q['wall']:.0f}", q["memory_gb"]] for q in queue]
    full = [[t, f"{C['owed'][c]:,}", f"{C['n'][c]:,}"] for c, t in COUNTS.items()]
    choice = load_json(BASE / "speed/decision.json") if (BASE / "speed/decision.json").exists() else None
    text = ["# 上层直接指挥（U）", "", f"核的是 {BASE}，做完了 {gates} 关；数据在 {commit[:7]}；核对、报表在 {batch.head()[:7]}。", "", *us.lines(R), "## 核对", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), f"乙二里用到先退开的 {len(C['left'])} 局：{'、'.join(C['left']) or '没有'}。", "",
            "## 账", "", *hs.table(["发了几次", "拿到用量", "没拿到用量", "估多少美元", "最贵一次", "输入 token", "输出 token", "命中缓存", "照 0.4 美元算能省", "出错的几类"], [[book["calls"], book["paid"], book["no_usage"], f"{book['usd'] / 1e6:.2f}", f"{book['worst'] / 1e6:.4f}", f"{book['in']:,}", f"{book['out']:,}", f"{book['cached']:,}", f"{saved:.2f}", json.dumps(book["lost"], ensure_ascii=False)]]), "按官方单价估的，不是账单。", "",
            "## 画图的开关", "", "没有量" if choice is None else f"逐位{'相同' if choice['same'] else '不同'}；A 画 {choice['wall']['A draw']:.1f} 秒、不画 {choice['wall']['A none']:.1f} 秒，B 不画 {choice['wall']['B none']:.1f} 秒、画 {choice['wall']['B draw']:.1f} 秒，少 {100 * choice['saved']:.1f}%：{'照原来的画' if choice['draw'] else '换成不画'}。", "", "## 开销", "", *hs.table(["段", "局", "并发", "秒", "可用内存最低 GB"], use)]
    rep = {"gates": gates, "gates_passed": done, "passed": R["ok"], "propose": R["propose"], "why": R["why"], "commit": commit, "report_commit": batch.head(), "items": plain_(items), "counts": full, "till": book, "speed": choice, "report": R, "predictions": us.predictions(R), "read": us.reading(R), "rows": us.steps_of(C["main"], C["talk"]), "left": C["left"]}
    if save:
        out = BASE / REPORT
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


# ======================================================================
# 假批次
# ======================================================================
SMALL = {800: 10, 100: 10, 50: 10, 30: 5, 20: 5, 15: 5, 7: 2}       # 故意弄错时用缩小的规模；5 个起点，重抽 300 次
INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "draw": False}
FEW = 4                                                             # 合成检查开几个进程，--jobs 可以改


def threads():
    import torch
    torch.set_num_threads(1)


def save(where, rec, **more):
    Path(where).parent.mkdir(parents=True, exist_ok=True)
    np.savez(where, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_one(job):
    """job：(存哪, 清单里的一局, 多记的)。重放的照存下的答复走。"""
    from cerebel.evaluation import upper_synth as syn
    path, t, more = job
    if more is None:
        return save(path, syn.old_of(t))
    kw = {"asks": hs.load(BASE / t["src"])["meta"]["asks"]} if t["path"].startswith("replay/") else {"dead": 0.0} if t["path"].startswith("again/") else {"dead": 0.02} if t.get("arm") == us.NEW and t["path"].startswith("main/") else {}
    save(path, syn.play_line(t, **kw), **{**INFO, **more, "goal_name": t.get("goal"), "start_desc": f"init_states[{t['start']}]"})      # 只补跑批的进程另写的那几样；清单的字段照逐步记录真写成什么样算


def fake_till(folder):
    from cerebel.evaluation.upper_flow import Till
    book = Till(folder)
    rng = np.random.default_rng(3)
    for i in range(60):
        no = book.book(f"第 {i} 次", ("new", "old", "probe")[i % 3])
        if i % 13 == 5:
            book.lost(no, "timeout")
        elif i % 17 != 6:
            book.paid(no, {"in": int(rng.integers(900, 2600)), "out": int(rng.integers(40, 300)), "cached": int(rng.integers(0, 800)), "thought": 20}, "假的")
        if i == 30:
            with open(book.path, "ab") as f:
                f.write(b'{"what": "paid", "no"')                   # 写到一半断了电
    return book


def fake(root, small=False, spoil=True):
    """假批次从头走完三关：旧记录，封存 → 各段 → 三关、核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE, REGIONS, DEVICE, SAYS
    from unittest import mock

    from cerebel.evaluation import upper_synth as syn
    keep, root, said, me = (BASE, REGIONS, DEVICE, SAYS, KEPT[0], TAG[0]), Path(root), io.StringIO(), sys.modules[__name__]
    patch = [mock.patch.object(us, "STARTS", 5 if small else us.STARTS), mock.patch.object(us, "DRAWS", 300 if small else us.DRAWS), mock.patch.object(us, "SCALE", SMALL if small else {}), mock.patch.object(us, "T_OLD", str(root / "old/T")), mock.patch.object(us, "R_OLD", str(root / "old/R"))]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE, REGIONS, DEVICE, SAYS = root / "U", syn.REGIONS, "cpu", (dict(syn.syn.VEC), None)
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            X, all_ = {x["path"]: x for x in us.registered()}, {t["path"]: t for p in plan.PARTS if not p.startswith(("again", "speed")) for t in plan.tasks(p)}
            fake_till(BASE / "till")
            with contextlib.redirect_stdout(said), Pool(FEW, initializer=threads) as pool:
                pool.map(fake_one, [(x["old"], all_[p], None) for p, x in X.items() if x["old"]], chunksize=1)
                mine, own = sorted(str(p) for p in (root / "old").rglob("*.npz")), root / "old.sha256"
                own.write_text("".join(f"{digest_of(p)}  {p}\n" for p in mine))
                stack.enter_context(mock.patch.object(me, "SEALS", {str(own): (len(mine), digest_of(own))}))
                for part in [p for g in GATE for p in GATE[g]]:
                    units = [[t for t in u if t["path"] in X] for u in units_of(part)] if not part.startswith("again") else [[t] for t in plan.sames(lost([t["path"] for x in GATE[int(part[-1])][:2] for t in plan.tasks(x) if t["path"] in X]), "again")]
                    units = [u for u in units if u]
                    pool.map(fake_one, [(BASE / t["path"], t, {"git_commit": batch.head(), "part": part, "began": 0.0}) for u in units for t in u], chunksize=1)
                    batch.write_new({file_of(part): json.dumps({"part": part, "units": units, "commit": batch.head(), "ckpt_sha256": "x", "ema": "y", "draw": False}, ensure_ascii=False)})
            extra = ["--sizes", *(map(str, (SMALL[800], SMALL[100], SMALL[50], SMALL[15]) if small else (800, 100, 50, 15))), "--starts", str(us.STARTS), "--draws", str(us.DRAWS), "--jobs", str(FEW)]
            gold = lambda: (True, "假的")
            with contextlib.redirect_stdout(said):
                wires = wired(FEW)
                gates = [gate(g, FEW, gold, extra) for g in GATE] if small else []
                half = [verify(g, FEW, gold, extra, save=False) for g in (1, 2)] if small else []      # 停在第一、第二关的时候也出得来报表
            quiet = said.getvalue()
            KEPT[0] = {}
            ok = lambda **kw: verify(3, FEW, gold, extra, **kw)
            with contextlib.redirect_stdout(said):
                went = ok()
            caught = spoils(ok, X) if spoil else {}
            text = (BASE / REPORT / "report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 上层说做完了、末帧谓词没过的", "## 停在哪一关", "## 五条", "## 每个目标、每一支做成多少", "## 照剧本 − 照剧本，关着", "## 新的 − 照剧本", "## 新的 − 老的", "## 上层说了什么", "## 问了几次", "## 插话", "## 追问", "## G3：", "## G5：", "## 怎么结束的", "## 预测", "## 照第 7 节怎么读", "## 核对", "## 账", "## 开销")
            fits = small or went and all(v["n"] == us.TESTS[i][4] for i, c in went["report"]["tests"].items() for v in c["each"].values())
            wrote = not small or all((BASE / f"gates/gate{g}.json").exists() for g in GATE)
            fine = bool(went and wires and all(half) and fits and wrote and all(x in text for x in heads) and len(went["predictions"]) == 14 and "None" not in text and "nan" not in text.lower() and all(good for _, good, _ in went["items"]) and "做成" not in quiet)
            out = [(f"假批次从头走完{'三关、' if small else ''}报表（{n:,} 个假记录）", fine, "；".join(f"{a.split('：')[0][:14]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS, FAR, MONEY)) + f"；三关只印过没过 {gates}" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught)} 种；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(dict.fromkeys(r)) or '没有抓住'}" for k, (_, r) in caught.items())))
        finally:
            BASE, REGIONS, DEVICE, SAYS, KEPT[0], TAG[0] = keep
    return out


def spoils(ok, X):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock
    got, me = {}, sys.modules[__name__]
    head = lambda s: next(t for t in (*(t for t, *_ in ITEMS), FULL, EACH, NUMBERS, FAR, MONEY, WHOLE_, OLDS) if s in t)[:14]
    full, olds, each, nums, money, count, jia, yi2, bing, first, who, cmd, back, asked, when_, spoke, ding, feed, slack, glance = map(head, ("齐全：照登记", "照封存清单没有变", "脚本逐局比", "报表里的每一个数", "账：", "每一条都核全了", "甲. ", "乙二. ", "丙. ", "开局逐位相同", "是谁发的", "照公式另算，逐位相同", "收尾：", "4. 每次问", "4. 第几步交", "5. 每一句", "丁. ", "喂的五样", "余量和关节", "那一眼、走没走"))

    def attempt(what, by, paths=(), change=lambda: None, patch=contextlib.nullcontext, made=()):
        was, said = {p: (Path(p).read_bytes(), os.stat(p)) for p in paths}, io.StringIO()
        change()
        TAG[0] = "" if patch is contextlib.nullcontext else what
        try:
            with contextlib.redirect_stdout(said), patch():
                went = ok(save=False)
        except SystemExit as x:
            went, said = False, io.StringIO(f"| 拒绝：{str(x)[:20]} | **不通过** |")
        rows = [x.split(" | ")[0][2:] for x in said.getvalue().splitlines() if x.startswith("| ") and "| **不通过** |" in x]
        got[what] = not went and any(x.startswith(by) for x in rows), [re.split("[：，；（]", x)[0][:16] for x in rows]
        for p, (y, s) in was.items():
            Path(p).write_bytes(y)
            os.utime(p, ns=(s.st_atime_ns, s.st_mtime_ns))
        for p in made:
            p.unlink()

    def record(path, g):
        p = BASE / path

        def change():
            rec = hs.load(p)
            g(rec)
            save(p, rec)
        return [p], change

    def rewrite(p, g):
        def change():
            x = load_json(p)
            g(x)
            p.write_text(json.dumps(x, ensure_ascii=False))
        return [p], change

    def nudge(key, at, how=lambda v: np.nextafter(v, np.inf)):
        def g(rec):
            rec[key][at] = how(rec[key][at])
        return g
    meta = lambda f: lambda rec: f(rec["meta"])
    some = lambda ok_: next(p for p in X if p.startswith("main/") and "_new_" in p and ok_(hs.load(BASE / p)["meta"]))
    taken = lambda m: [a for a in m["asks"] if a["fate"] == "taken"]
    a, old, script = some(lambda m: m["over"]["why"] == "done" and len(taken(m)) > 2 and any(v["left"] for v in m["moves"])), "main/steps/G1_old_ep001.npz", "main/steps/G3_script_ep001.npz"
    talk5, replay, plan_, book = "talk/steps/t5_G7_new_ep002.npz", "replay/main_G1_new_ep001.npz", file_of("scripts"), BASE / "till/till.jsonl"
    # 清单、来源、旧记录
    attempt("少一局", full, [BASE / a], (BASE / a).unlink)
    ghost = BASE / "main/steps/G3_script_ep900.npz"
    attempt("多一局", full, change=lambda: save(ghost, hs.load(BASE / script)), made=[ghost])
    attempt("没有提交干净", full, *record(a, meta(lambda m: m.update(git_dirty=True))))
    attempt("有一段不在同一个提交上", full, *rewrite(plan_, lambda x: x.update(commit="别的")))
    attempt("说法用错了一种", full, *record(a, meta(lambda m: m["words"].__setitem__(0, "别的话"))))
    attempt("看肘的开关记反了", full, *record(script, meta(lambda m: m.update(look=False))))
    attempt("要的是看一眼，实际退回去了", full, *record(a, meta(lambda m: m["fit"].update(got="now", why="unreadable"))))
    attempt("模型中途换了", full, *record(a, meta(lambda m: m["asks"][1].update(model="另一个"))))
    attempt("旧记录变了一个文件", olds, *record(Path(next(x["old"] for x in X.values() if x["old"])).resolve(), meta(lambda m: m.update(别的=1))))
    # 接线核对
    attempt("甲：状态差末位", jia, *record("wire/jia/steps/top_1_look_ep001.npz", nudge("state_eef_quat", (3, 1))))
    attempt("乙：报的事少一件", jia, *record("wire/yi/steps/wait_1_look_ep001.npz", meta(lambda m: m["events"].pop())))
    attempt("乙二：看肘开的那局不同", yi2, *record("wire/yi2/steps/b3_script_ep001.npz", nudge("state_obj_pos", (-1, 2, 0))))
    attempt("丙：走上层那条路的不同", bing, *record("wire/bing/steps/G1_fake_ep001.npz", nudge("state_obj_quat", (-1, 1, 0))))
    attempt("丙：正式那批和参照不同", bing, *record("main/steps/G4_script_ep001.npz", nudge("state_site_pos", (-1, 1, 0))))
    attempt("老的那支开局不同", first, *record(old, nudge("state_obj_pos", (0, 2, 0))))
    attempt("丁：重放的最后一步不同", ding, *record(replay, nudge("state_obj_pos", (-1, 2, 0))))
    attempt("丁：重放的图不同", ding, *record(replay, meta(lambda m: m["asks"][-1]["images"].__setitem__(-1, "x"))))
    # 执行
    attempt("实发的命令差末位", cmd, *record(a, lambda r: nudge("action_cmd", (int(np.flatnonzero(r["follow_who"])[3]), 0))(r)))
    attempt("老的收尾没有停在原地", cmd, *record(old, nudge("action_cmd", (-3, 1), lambda v: v + 0.01)))
    attempt("谁发的记错一步", who, *record(a, lambda r: r["follow_who"].__setitem__(-1, 0)))
    attempt("余量那一列差末位", slack, *record(a, nudge("state_arm_slack", 5)))
    attempt("那一眼选了什么记反", glance, *record(a, meta(lambda m: next(v for v in m["moves"] if v["glance"])["glance"].update(go=None))))
    attempt("喂的手差末位", feed, *record(a, nudge("follow_hand", (2, 1, 0))))
    attempt("停在原地的那一步记错", back, *record(a, meta(lambda m: m.update(still=m["still"] - 1))))
    # 上层那一层
    for what, by, g in (("少记一次问", asked, lambda m: m["asks"].pop()), ("能说的多一句", asked, lambda m: m["asks"][1]["can"].append("取消吧")), ("能说的少一句", asked, lambda m: m["asks"][1]["can"].pop()), ("情形号没变", asked, lambda m: m["asks"][1].update(number=m["asks"][0]["number"])), ("少给一条消息", asked, lambda m: m["asks"][1].update(text=m["asks"][1]["text"].replace("The lower layer reported: ", "", 1))),
                        ("最后一帧不是此刻的", asked, lambda m: m["asks"][1]["frames"].__setitem__(-1, m["asks"][1]["step"] - 1)), ("提示词改了一个字", asked, lambda m: m.update(system=m["system"] + " ")), ("L 早一步", when_, lambda m: m["asks"][1].update(L=m["asks"][1]["L"] - 1)), ("晚一步才交", when_, lambda m: m["asks"][1].update(at=m["asks"][1]["at"] + 1)), ("旧主意收下了", when_, lambda m: m["asks"][1].update(fate="dropped", why="number")),
                        ("给人多说了一句", spoke, lambda m: m["voiced"].append(m["voiced"][-1])), ("谁说的记错", spoke, lambda m: m["own"].pop())):
        attempt(what, by, *record(a, meta(g)))
    attempt("插话晚了一步", spoke, *record(talk5, meta(lambda m: m["spoken"][0].update(step=m["spoken"][0]["step"] + 1))))
    attempt("没按停", spoke, *record(talk5, meta(lambda m: m["halts"].clear())))
    # 账
    lines_ = lambda: book.read_text().splitlines()
    attempt("账上重号", money, [book], lambda: book.write_text("\n".join([*lines_(), lines_()[0]]) + "\n"))
    attempt("账上有一笔算错", money, [book], lambda: book.write_text("\n".join(x.replace('"usd": ', '"usd": 1') if i == 1 else x for i, x in enumerate(lines_())) + "\n"))
    # 少核了
    one_ = us.one
    attempt("有几局没有核", count, patch=lambda: mock.patch.object(us, "one", lambda rec, x, *z: (lambda y: dict(y, n=Counter()) if x.get("goal") == "G5" else y)(one_(rec, x, *z))))
    alike_ = us.alike
    attempt("丙没有比", bing, patch=lambda: mock.patch.object(us, "alike", lambda a_, b_, r, **k: [("丙", "没有比")] if r == "丙" else alike_(a_, b_, r, **k)))
    # 数法
    contrast_, row_, coped_ = us.contrast, us.row_of, us.coped
    attempt("判据两支贴反", nums, patch=lambda: mock.patch.object(us, "contrast", lambda rows, key, goals, p, q, *z, **k: contrast_(rows, key, goals, q, p, *z, **k)))
    attempt("做成没有看末帧", each, patch=lambda: mock.patch.object(us, "row_of", lambda *z: (lambda y: dict(y, won=all(y["done"])))(row_(*z))))
    attempt("插话没走到也算应对", each, patch=lambda: mock.patch.object(us, "coped", lambda *z: (lambda y: y if y["reached"] else dict(y, ok=True))(coped_(*z))))
    attempt("喊得住没有查", each, patch=lambda: mock.patch.object(us, "row_of", lambda *z: (lambda y: dict(y, held=y["held"] and [0, 0]))(row_(*z))))
    attempt("连不上的没有用补的那一份", each, patch=lambda: mock.patch.object(me, "swapped", lambda v, two: v))
    attempt("重抽的种子换了", nums, patch=lambda: mock.patch.object(us, "SEED_DRAW", 1))
    attempt("预测判反了", nums, patch=lambda: mock.patch.object(us, "BETS", {k: {i: (w if w is None else not w, p, q) for i, (w, p, q) in v.items()} for k, v in us.BETS.items()}))
    return got


# ======================================================================
def synth():
    from cerebel.evaluation import upper_synth as syn
    batch.need_clean()
    items = syn.items(n_jobs=FEW)
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, text = all(x for _, x, _ in items), ["# U：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain_(items)}), BASE / "synth/report.md": "\n".join(text) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def right_package():
    """包是可编辑安装，指着别的工作树的时候会悄悄用错：不是这一份就不跑。"""
    import cerebel
    if Path(cerebel.__file__).resolve().parents[2] != Path(__file__).resolve().parents[1]:
        raise SystemExit("导入的 cerebel 不是这个工作树里的：先设 PYTHONPATH=这里的 src")


def main():
    global BASE, FEW
    right_package()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "speed", "run", "wired", "probe", "gate", "verify", "till", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=plan.OUT)
    parsers["synth"].add_argument("--jobs", type=int, default=FEW)
    for c in ("speed", "run"):
        parsers[c].add_argument("--jobs", type=int, default=JOBS)
    parsers["run"].add_argument("part", choices=[p for g in GATE for p in GATE[g]])
    parsers["gate"].add_argument("gate", type=int, choices=tuple(GATE))
    parsers["verify"].add_argument("--gates", type=int, choices=tuple(GATE), default=3)
    parsers["till"].add_argument("--lift")
    parsers["worker"].add_argument("part", choices=plan.PARTS)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.part, a.i, a.n)
    if a.cmd == "synth":
        FEW = a.jobs
    if a.cmd == "till":
        if a.lift:
            till().lift(a.lift)
        print(json.dumps(till().told(), ensure_ascii=False, indent=1))
        return None
    do = {"synth": synth, "speed": lambda: speed(a.jobs), "run": lambda: run(a.part, a.jobs), "wired": wired, "probe": probe, "gate": lambda: gate(a.gate), "verify": lambda: verify(a.gates)}
    sys.exit(0 if do[a.cmd]() else 1)


if __name__ == "__main__":
    main()
