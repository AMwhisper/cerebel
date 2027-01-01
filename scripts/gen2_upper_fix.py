"""补停、继续、取消（U 补）的运行入口。设计、判据、登记见 docs/gen2/upper_fix.md；清单在 evaluation/upper_fix_plan.py。

    python scripts/gen2_upper_fix.py seal before|after  # U 的旧记录照封存清单逐个核：用以前、用完以后各一遍
    python scripts/gen2_upper_fix.py pace               # 乙每组 50 段量快慢，估整个要多久
    python scripts/gen2_upper_fix.py yi                 # 乙五组、真线程、包和不包；丙 18 种弄错。不用显卡
    python scripts/gen2_upper_fix.py replay             # 甲：870 局不联网重放，另存那 16 次的整份请求
    python scripts/gen2_upper_fix.py check              # 核对一、二：旧记录、新回放各另推一遍，逐位比，文字只变 16 次
    python scripts/gen2_upper_fix.py --out 仓库外 dry   # 真场景里把两条路各走一小遍，不联网：甲挑 12 局重放、核对；丁拿假模型走 6 局、D 两次各 3 遍、报表
    python scripts/gen2_upper_fix.py probe → ding → dee # 联网：先叫一次，A、B、C 各 10 局连补局，D 48 次
    python scripts/gen2_upper_fix.py report             # 丁的核对、判据、账 → report/
    python scripts/gen2_upper_fix.py till
    小补（登记在同一份专题的最后）：都加 --out runs/gen2_upper_fix_b，不联网
    python scripts/gen2_upper_fix.py --out runs/gen2_upper_fix_b seal before|after      # 照 runs/gen2_upper_fix 的封存清单核
    python scripts/gen2_upper_fix.py --out runs/gen2_upper_fix_b yi → again → same      # 乙、丙；870 + 32 局重放；和 runs/gen2_upper_fix 里的同一局逐位比
    python scripts/gen2_upper_fix.py --out runs/gen2_upper_fix_b threads                # 只把真线程 10 种重跑一遍

输出在 runs/gen2_upper_fix/（--out 换目录），不覆盖已有的，中断了用同一条命令续跑。都在同一个没有未提交改动的提交上。API key 只由 openai 库从环境变量读，不打印、不记。
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH, ROOT, Config
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import upper_fix_plan as fx
from cerebel.evaluation import upper_fix_stats as fs
from cerebel.evaluation import upper_plan as plan
from cerebel.evaluation import upper_stats as us
from cerebel.evaluation.batch import load_json

BASE, OLD = Path(fx.OUT), Path(fx.OLD)
SMALL = "runs/gen2_upper_fix_b"                                     # 小补写在这里；旧的在 fx.OUT，封存，只读
JOBS, TALKING, EACH_GB, LEAST_GB = 12, 4, 3.5, 8.0                  # 最多几个进程；丁最多几个；一个进程用多少内存；可用内存低到多少就停下来减进程。开跑以前要够：几个进程 × 每个用的 + 低线
FEW = [fx.SIXTEEN[0][0], fx.SIXTEEN[8][0], *(plan.talk(k, e)["path"] for k, e in ((1, 0), (2, 1), (2, 7), (4, 1), (4, 6), (5, 2), (7, 0), (8, 1))), plan.main("G4", plan.NEW, 5)["path"], plan.main("G2", plan.NEW, 0)["path"]]      # 走一小遍挑的：没拿稳的两局，改口换好了的、停了接着做的、取消的，再试过的
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item() if hasattr(v, "item") else list(v)) + "\n"


def memory():
    return int(next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable")).split()[1]) / 1048576


def passed(name):
    """前一步过了没有，是不是同一份程序。"""
    p = BASE / name
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit(f"{name} 还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit(f"{name} 以后改过代码：先重做")


def small():
    """这一回是不是小补。"""
    return BASE.resolve() == (Path(ROOT) / SMALL).resolve()


# ======================================================================
# 封存
# ======================================================================
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else "没有"


def seal(when):
    what, (path, n, own) = (fx.OUT, fx.SEAL_B) if small() else (fx.OLD, fx.SEAL)
    top = (Path(ROOT) / what).resolve().parents[1]                  # 清单里的路径从主目录算起
    want = {x[66:].strip(): x[:64] for x in (top / path).read_text().splitlines()}
    with ProcessPoolExecutor(8) as pool:
        got = list(pool.map(digest, [top / p for p in want], chunksize=64))
    there = {str(p.relative_to(top)) for p in (top / what).rglob("*") if p.is_file()}
    bad = [f"变了或者没有的 {sum(a != b for a, b in zip(got, want.values()))} 个"] * (got != list(want.values())) + ["清单自己变了"] * (digest(top / path) != own) + [f"应为 {n} 个，实有 {len(there)}"] * (there != set(want) or len(want) != n)
    print(f"旧记录 {len(want):,} 个文件：{'、'.join(bad) or '没有变'}", flush=True)
    (BASE / "gates").mkdir(parents=True, exist_ok=True)
    (BASE / f"gates/seal_{when}.json").write_text(dump({"passed": not bad, "commit": batch.head(), "files": len(want), "bad": bad}))
    return not bad


# ======================================================================
# 乙、丙
# ======================================================================
def _yi(job):
    from cerebel.evaluation import upper_fix_synth as syn
    what, x = job
    try:
        if what == "段":
            return syn.run(x)
        if what == "包":
            return {"job": x, "same": syn.unwrapped(*x)}
        if what == "线程":
            return {"job": x, "bad": syn.one_thread(x)[0]}
        if what == "新线程":
            return {"job": x, **syn.one_new_thread(x)}
        return {"job": x, "wrong": syn.mutant(x)}
    except Exception as e:                                          # 跑到报错的也算犯规，不许少算一段
        return {"job": x, "bad": [("报错", f"{type(e).__name__} {str(e)[:120]}")], "free": 0, "met": Counter(), "asks": 0, "words": 0, "resumed": 0, "same": False, "wrong": (x, ["报错"], [], ""), "shown": {}, "left_out": Counter(), "struck": False, "tail": 0, "犯规": [("报错", type(e).__name__)], "反例看得见": False, "说明": str(e)[:120]}


def yi_jobs(few=None):
    from cerebel.evaluation import upper_fix_synth as syn
    return [(g, i) for g, v in syn.groups().items() for i in range(len(v) if few is None else min(few, len(v)))]


def spawn(n):
    os.environ["OMP_NUM_THREADS"] = "1"
    return ProcessPoolExecutor(n, mp_context=get_context("spawn"))


def pace(n_jobs):
    from cerebel.evaluation import upper_fix_synth as syn
    total = {g: len(v) for g, v in syn.groups().items()}
    want = 0.0
    with spawn(n_jobs) as pool:
        list(pool.map(_yi, [("段", ("丁", i)) for i in range(n_jobs * 2)]))      # 先热一遍
        for g, n in total.items():
            t = time.time()
            list(pool.map(_yi, [("段", (g, int(i))) for i in np.linspace(0, n - 1, 50)], chunksize=1))
            each = (time.time() - t) / 50
            want += each * n
            print(f"{g}：{n} 段，50 段 {each * 50:.1f} 秒", flush=True)
    print(f"五组估 {want / 60:.0f} 分钟（{n_jobs} 个进程）", flush=True)
    return want < 2400


def yi(n_jobs):
    batch.need_clean()
    from cerebel.evaluation import upper_fix_synth as syn
    t0, J = time.time(), [("段", x) for x in yi_jobs()]
    with spawn(n_jobs) as pool:
        R = list(pool.map(_yi, J, chunksize=8))
        W = list(pool.map(_yi, [("包", (k, n)) for k in syn.CASES for n in syn.STEPS], chunksize=2))
        T = list(pool.map(_yi, [("线程", k) for k in syn.THREADS]))
        N = list(pool.map(_yi, [("新线程", k) for k in syn.NEWER]))
        M = list(pool.map(_yi, [("弄错", k) for k in syn.WRONG]))
    met = sum((r["met"] for r in R), Counter())
    lack, shown = syn.lacking(met), {}
    for r in R:
        shown = {**r["shown"], **shown}                             # 每格留头一个例子
    by = {g: {"｜".join(k): v for k, v in sorted(sum((r["met"] for r in R if r["job"][0] == g), Counter()).items())} for g in ("甲", "乙")}
    left_out = {g: dict(sum((r["left_out"] for r in R if r["job"][0] == g), Counter())) for g in ("甲", "乙")}
    D = [(syn.groups()["丁"][r["job"][1]], r) for r in R if r["job"][0] == "丁"]
    missed = [[x["case"], x["L"]] for x, r in D if not r["struck"]]
    short = [[x["case"], x["L"], r["tail"]] for x, r in D if r["tail"] < 3 * x["L"] + syn.TAIL]
    landed = {tuple(x) for x in missed} == syn.CANNOT and not short
    groups = {g: {"段": len(Q := [r for r in R if r["job"][0] == g]), "犯规": sum(bool(r["bad"]) for r in Q), "放过几步": sum(r["free"] for r in Q), "问": sum(r["asks"] for r in Q), "人说": sum(r["words"] for r in Q), "接着做": sum(r["resumed"] for r in Q)} for g in syn.groups()}
    wrong = [{"弄错": n, "该由": by, "抓住的": got, "不弄错时": clean, "抓住": not clean and by in got} for n, clean, got, by in (r["wrong"] for r in M)]
    ok = not any(r["bad"] for r in R) and not lack and all(r["same"] for r in W) and not any(r["bad"] for r in T) and all(x["抓住"] for x in wrong) and len(R) == len(J) and len(wrong) == len(syn.WRONG) and landed and all(not r["犯规"] and r["反例看得见"] for r in N)
    rep = {"passed": ok, "commit": batch.head(), "seconds": round(time.time() - t0), "groups": groups, "broken": [{"job": r["job"], "bad": r["bad"]} for r in R if r["bad"]][:200], "met": {"｜".join(k): v for k, v in sorted(met.items())}, "lacking": lack, "never": sorted(syn.NEVER), "met_by": by, "left_out": left_out, "examples": shown, "struck": {"段": len(D), "撞到": len(D) - len(missed), "撞不到": missed, "尾巴不够": short}, "new_threads": [{"哪一种": r["job"], **{k: r[k] for k in ("犯规", "反例看得见", "说明")}} for r in N], "wrapped": {"段": len(W), "不同": [r["job"] for r in W if not r["same"]]}, "threads": [{"哪一种": r["job"], "犯规": r["bad"]} for r in T], "wrong": wrong}
    batch.write_new({BASE / "yi/report.json": dump(rep)})
    print(f"乙：{len(R):,} 段，犯规 {sum(bool(r['bad']) for r in R)}，没碰上的格 {len(lack)}；丁组撞到 {len(D) - len(missed)}/{len(D)}，撞不到 {missed}，尾巴不够 {len(short)}；真线程 {len(T) + len(N)} 种，犯规 {sum(bool(r['bad']) for r in T) + sum(bool(r['犯规']) for r in N)}；包和不包不同的 {sum(not r['same'] for r in W)}；丙：{len(wrong)} 种，抓住 {sum(x['抓住'] for x in wrong)} → {'过' if ok else '没过，停'}；{rep['seconds']} 秒", flush=True)
    return ok


def threads(n_jobs):
    """真线程 10 种单独重跑一遍。"""
    batch.need_clean()
    from cerebel.evaluation import upper_fix_synth as syn
    with spawn(n_jobs) as pool:
        T = list(pool.map(_yi, [("线程", k) for k in syn.THREADS]))
        N = list(pool.map(_yi, [("新线程", k) for k in syn.NEWER]))
    ok = not any(r["bad"] for r in T) and all(not r["犯规"] and r["反例看得见"] for r in N) and len(T) + len(N) == 10
    rep = {"passed": ok, "commit": batch.head(), "threads": [{"哪一种": r["job"], "犯规": r["bad"]} for r in T], "new_threads": [{"哪一种": r["job"], **{k: r[k] for k in ("犯规", "反例看得见", "说明")}} for r in N]}
    batch.write_new({BASE / "threads/report.json": dump(rep)})
    print(f"真线程 {len(T) + len(N)} 种，犯规 {sum(bool(r['bad']) for r in T) + sum(bool(r['犯规']) for r in N)} → {'过' if ok else '没过，停'}", *(f"{r['job']}：{r['说明']}" for r in N), sep="\n", flush=True)
    return ok


# ======================================================================
# 一段一段地跑：甲、丁
# ======================================================================
def worker(part, i, n, dry):
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import upper_fix_run as fr
    from cerebel.evaluation import upper_flow as uf
    from cerebel.evaluation import upper_run as ur
    from cerebel.evaluation.entry_rig import CARDS, UPPER, teach
    from cerebel.evaluation.memory_run import sha
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    todo = [t for t in sorted(load_json(BASE / f"plans/{part}.json")["tasks"], key=lambda t: t["scene"])[i::n] if not (BASE / t["path"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    goals = [s["goal"] for s in specs]
    if [s["text"] for s in specs] != ur.TEXTS:
        raise SystemExit("指令与编号对不上")
    book = None if part in ("replay", "again") else till()
    outlet = None if book is None else fr.fake_outlet(book) if dry else uf.Outlet(book, "fix")
    scene = at = None
    with tempfile.TemporaryDirectory() as d:
        root = teach(d)
        memory_ = {"upper": sha(root / UPPER), **{p.stem: sha(p) for p in sorted((root / CARDS).glob("*.json"))}}
        for t in todo:
            if book is not None and book.told()["stops"]:
                raise SystemExit("账上停住了")
            t0 = time.time()
            if at != t["scene"]:
                if scene is not None:
                    scene.close()
                scene, at = LiberoGoalScene(t["scene"], substeps=True, horizon=plan.HORIZON, draw_every_step=True), t["scene"]
            init = scene.init_states[t["start"]]
            kept = None
            if part in ("replay", "again"):
                r, full, log, kept = fr.replay(scene, kit, root, t, init, goals, hs.load((OLD if part == "replay" else Path(fx.OUT)) / t["src"])["meta"]["asks"])
            else:
                r, full, log = fr.talk(scene, kit, root, t, init, goals, outlet)
            who = dict(info, **{**t, "part": part, "draw": True}, goal_name=t.get("goal"), ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), began=t0, seconds=round(time.time() - t0, 2), memory=memory_, fixtures="random")
            if kept is not None:
                q = BASE / "requests" / (Path(t["path"]).stem + ".json")
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_text(json.dumps({"src": t["src"], **kept}, ensure_ascii=False))
            batch.save_once(BASE / t["path"], {**log.arrays(dict(who, **{a: b for a, b in r.items() if a not in t})), **full}, i)
            print(t["path"], flush=True)                            # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


def launch(part, tasks, n_jobs, dry=False):
    """→ 全部跑完、没有出错没有。"""
    if not dry:
        batch.need_clean()
    p, mine = BASE / f"plans/{part}.json", {"part": part, "commit": batch.head(), "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "ema": hd.CKPT_EMA, "design_sha256": fx.DESIGN_SHA256, "tasks": tasks}
    if p.exists():
        if load_json(p) != json.loads(json.dumps(mine)):
            raise SystemExit(f"{p} 与这次的提交或清单不同：不能接着跑，也不覆盖")
    else:
        batch.write_new({p: dump(mine)})
    gaps = lambda: sum(not (BASE / t["path"]).exists() for t in tasks)
    todo, t0, low = gaps(), time.time(), [memory()]
    print(f"{part}：{len(tasks)} 局，还差 {todo} 局；提交 {mine['commit'][:7]}；可用内存 {low[0]:.1f} GB", flush=True)
    n_jobs, procs, short = min(n_jobs, max(todo, 1)), [], False
    if todo and low[0] < n_jobs * EACH_GB + LEAST_GB:
        raise SystemExit(f"{n_jobs} 个进程要 {n_jobs * EACH_GB + LEAST_GB:.0f} GB 可用内存，现在不够：减进程，或者等一等")
    (BASE / "logs").mkdir(parents=True, exist_ok=True)
    for i in range(n_jobs if todo else 0):
        with open(BASE / f"logs/{part}_worker{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--out", str(BASE), "worker", part, str(i), str(n_jobs), *["--dry"] * dry], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    while any(q.poll() is None for q in procs):
        time.sleep(2)
        low.append(memory())
        if low[-1] < LEAST_GB and not short:
            short = True
            for q in procs:
                q.terminate()                                       # 只停自己开的
    codes, left = [q.wait() for q in procs], gaps()
    with open(BASE / "logs/queue.jsonl", "a") as f:
        f.write(json.dumps({"part": part, "wall": round(time.time() - t0, 1), "jobs": n_jobs, "ran": todo - left, "left": left, "codes": codes, "commit": mine["commit"], "memory_gb": round(min(low), 2)}) + "\n")
    print(f"总计 {time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 局；可用内存最低 {min(low):.1f} GB" + ("，不够，停下了：减进程再接着跑" if short else ""), flush=True)
    return not left and not any(codes)


def replay(n_jobs):
    passed("yi/report.json")
    passed("gates/seal_before.json")
    return launch("replay", fx.replays(), n_jobs)


# ======================================================================
# 核对一、二
# ======================================================================
def words():
    import torch
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    return {t: np.asarray(v) for t, v in zip(ck["instructions"], ck["instruction_embeddings"])}, {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def digests(seeds, device):
    import torch
    return {s: us.RULES.rs.digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


class Fresh(dict):
    def __missing__(self, seed):
        return None


def fresh_of(tasks):
    seeds = sorted({t["seed"] + n * us.RULES.SEED_STEP for t in tasks for n in range(40)})
    with get_context("spawn").Pool(1) as one:                       # 随机流的摘要要在显卡上算，另起进程
        return Fresh(one.apply(digests, (seeds, "cuda")))


def fed(say, rec, g):
    import torch
    torch.set_num_threads(1)
    if g["b"] is None:
        return []
    return us.RULES.feeds(rec, g["b"], {t: torch.from_numpy(v) for t, v in say[0].items()}, {k: torch.from_numpy(v) for k, v in say[1].items()}, Config(), us.RULES.places())[0]


def fixed_():
    return load_json(REGIONS_PATH)["instructions"], us.et.rules(), us.numbers_of(), us.books(), us.prompt()


def compare(say, fixed, fresh, commit, t):
    """甲的一局 → {path, bad, changed, steps, asks}。"""
    regions, num, nums, B, system = fixed
    line, old, p = dict(t, path=t["src"], src=None), hs.load(OLD / t["src"]), BASE / t["path"]
    out = {"path": t["src"], "bad": [], "changed": [], "steps": len(old["action_cmd"]), "asks": len(old["meta"]["asks"])}
    a = us.one(old, line, regions, num, nums, B, fresh, system)
    out["bad"] += [("旧记录照新规矩另推", f"{r} {w}") for r, w in a["bad"]]
    if not p.exists():
        return {**out, "bad": [*out["bad"], ("齐全", "没有新回放")]}
    new = hs.load(p)
    m = new["meta"]
    out["bad"] += [("齐全", k) for k, v in (("提交", commit is None or m["git_commit"] == commit and not m["git_dirty"]), ("种子、起点、来源", (m["seed"], m["start"], m["src"]) == (t["seed"], t["start"], t["src"])), ("权重", m["ckpt_sha256"] == hd.CKPT_SHA256 and m["ema_after"] == hd.CKPT_EMA)) if not v]
    bad, out["changed"] = fs.alike(new, old, t["src"])
    b = us.one(new, line, regions, num, nums, B, fresh, system, new_words=True)
    out["bad"] += bad + [("新回放照新规矩另推", f"{r} {w}") for r, w in b["bad"] + fed(say, new, b)] + fs.ruled(new)
    if t["src"] in fs.NEED_NO:
        q = BASE / "requests" / (Path(t["path"]).stem + ".json")
        out["bad"] += [("整份请求", w) for _, w in fs.request_bad(load_json(q), old, t["src"])] if q.exists() else [("整份请求", "没有存下来")]
    return out


def dry_replay(n_jobs):
    """正式以前在真场景里走一小遍：重放 12 局，照正式的走法核。"""
    T = [t for t in fx.replays() if t["src"] in FEW]
    if not launch("replay", T, n_jobs, True):
        return False
    fresh, say = fresh_of(T), words()
    R = [compare(say, fixed_(), fresh, None, t) for t in T]
    kinds = Counter(x["kind"] for t in T for x in hs.load(BASE / t["path"])["meta"]["told"])
    bad = [(r["path"], *b) for r in R for b in r["bad"]]
    print(f"重放 {len(R)} 局，{sum(r['steps'] for r in R):,} 步，{sum(r['asks'] for r in R)} 次问；接着做 {kinds['resumed']}、换好了 {kinds['switched']}、取消 {kinds['cancelled']} 次；文字变了 {[c for r in R for c in r['changed']]}；不对的 {len(bad)}：{bad[:6]}", flush=True)
    return not bad


def again_tasks():
    """小补：U 的 870 局、这次丁的 32 局，都照 runs/gen2_upper_fix 里存下的答复再走一遍。"""
    old = Path(fx.OUT)
    live = [t for p in sorted((old / "plans").glob("ding*.json")) for t in load_json(p)["tasks"]]
    return [dict(t, src=t["path"], path="again/" + t["path"].replace("/steps/", "_").replace("replay/", "")) for t in (*fx.replays(), *live)]


def again(n_jobs):
    passed("yi/report.json")
    passed("gates/seal_before.json")
    return launch("again", again_tasks(), n_jobs)


def same(say, fixed, fresh, commit, t):
    """小补的一局：和 runs/gen2_upper_fix 里的同一局整局逐位相同，连问话的字；新的再照新规矩另推、照十一条查一遍。"""
    regions, num, nums, B, system = fixed
    old, p = hs.load(Path(fx.OUT) / t["src"]), BASE / t["path"]
    out = {"path": t["src"], "steps": len(old["action_cmd"]), "asks": len(old["meta"]["asks"]), "bad": []}
    if not p.exists():
        return {**out, "bad": [("齐全", "没有新回放")]}
    new = hs.load(p)
    m = new["meta"]
    out["bad"] += [("齐全", k) for k, v in (("提交", m["git_commit"] == commit and not m["git_dirty"]), ("种子、起点、来源", (m["seed"], m["start"], m["src"]) == (t["seed"], t["start"], t["src"])), ("权重", m["ckpt_sha256"] == hd.CKPT_SHA256 and m["ema_after"] == hd.CKPT_EMA)) if not v]
    out["bad"] += us.alike(fs.bare(new), fs.bare(old), "和小补以前逐位相同", asks=True)
    live = "cues" in t
    line = dict(t, path=t["src"], src=None)
    plot = fs.Says(line) if live else None
    b = us.one(new, line, regions, num, nums, B, fresh, system, plot, new_words=True)
    out["bad"] += [("照新规矩另推", f"{r} {w}") for r, w in b["bad"] + fed(say, new, b)] + fs.ruled(new)
    return out


def compare_same(n_jobs):
    batch.need_clean()
    passed("yi/report.json")
    T = again_tasks()
    fresh, say = fresh_of(T), words()
    with get_context("fork").Pool(n_jobs) as pool:
        R = pool.map(partial(same, say, fixed_(), fresh, load_json(BASE / "plans/again.json")["commit"]), T, chunksize=4)
    there = {str(p.relative_to(BASE)) for p in (BASE / "again").rglob("*.npz")}
    bad = [(r["path"], *b) for r in R for b in r["bad"]] + [("文件", "齐全", "多出来或者少了")] * (there != {t["path"] for t in T})
    rep = {"passed": not bad, "commit": batch.head(), "rounds": len(R), "steps": sum(r["steps"] for r in R), "asks": sum(r["asks"] for r in R), "by": dict(Counter(b[1] for b in bad)), "bad": bad[:200]}
    batch.write_new({BASE / "gates/same.json": dump(rep)})
    print(f"重放：{len(R)} 局，{rep['steps']:,} 步，{rep['asks']:,} 次问；不同的 {len(bad)}：{rep['by']} → {'过' if not bad else '没过，停'}", flush=True)
    return not bad


def check(n_jobs):
    """核对一、二。只印哪一条、几局，不露成败。"""
    batch.need_clean()
    passed("yi/report.json")
    T = fx.replays()
    fresh, say = fresh_of(T), words()
    with get_context("fork").Pool(n_jobs) as pool:
        R = pool.map(partial(compare, say, fixed_(), fresh, load_json(BASE / "plans/replay.json")["commit"]), T, chunksize=4)
    there = {str(p.relative_to(BASE)) for p in (BASE / "replay").rglob("*.npz")}
    bad = [(r["path"], *b) for r in R for b in r["bad"]] + [("文件", "齐全", "多出来或者少了")] * (there != {t["path"] for t in T})
    changed = [[r["path"], *c] for r in R for c in r["changed"]]
    bad += [("文字", "问话的文字", f"变了 {len(changed)} 次，应为 16")] * (len(changed) != 16)
    ok = not bad
    rep = {"passed": ok, "commit": batch.head(), "rounds": len(R), "steps": sum(r["steps"] for r in R), "asks": sum(r["asks"] for r in R), "changed": changed, "by": dict(Counter(b[1] for b in bad)), "bad": bad[:200]}
    batch.write_new({BASE / "gates/one_two.json": dump(rep)})
    print(f"甲：{len(R)} 局，{rep['steps']:,} 步，{rep['asks']:,} 次问；文字变了 {len(changed)} 次；不对的 {len(bad)}：{rep['by']} → {'过' if ok else '没过，停'}", flush=True)
    return ok


# ======================================================================
# 丁
# ======================================================================
def till():
    from cerebel.evaluation.upper_flow import Till
    return Till(BASE / "till", calls=fx.CALLS, usd=fx.USD)


def told():
    x = till().told()
    print(f"账：{x['calls']} 次，约 {x['usd'] / 1e6:.3f} 美元，没拿到用量 {x['no_usage']}，出错 {x['lost'] or '没有'}，停住 {x['stops'] or '没有'}，模型 {'、'.join(x['models']) or '还没有叫'}", flush=True)
    return x


def ready_to_pay(name="till/probe.json"):
    passed("yi/report.json")
    passed("gates/one_two.json")
    batch.need_clean()
    if name:
        passed(name)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("环境变量 OPENAI_API_KEY 没有设")


def probe():
    """叫一次，核 key。"""
    ready_to_pay(None)
    from cerebel.evaluation.upper_flow import Outlet
    schema = {"type": "object", "properties": {"word": {"type": "string", "enum": ["ok"]}}, "required": ["word"], "additionalProperties": False}
    a = Outlet(till(), "probe").ask("Answer in the given format.", [], "Say ok.", [], schema, "probe")
    ok = a.error is None and '"ok"' in a.raw
    (BASE / "till/probe.json").write_text(dump({"passed": ok, "commit": batch.head(), "error": a.error, "model": a.model, "seconds": a.seconds}))
    print("叫通了" if ok else f"没叫通：{a.error or '答得不对'}", "；模型名", a.model, flush=True)
    return ok


def reached():
    """{(哪一种, 第几局, 起点): 走到那个时候没有}，从已经跑完的里数。"""
    out = {}
    for p in sorted((BASE / "ding/steps").glob("*.npz")):
        m = hs.load(p)["meta"]
        out[m["group"], m["episode"], m["start"]] = bool(m["spoken"])
    return out


def ding(n_jobs, dry=False):
    """A、B、C 各 10 局，没走到的照候补补。"""
    if not dry:
        ready_to_pay()
    first = [(k, j, s) for k in fx.ABC for j, s in enumerate(fx.STARTS[k]) if not dry or j < 2]
    want, n = first, 0
    while want:
        part = f"ding{n}"
        if not launch(part, [fx.one(k, j, s, dry) for k, j, s in want], n_jobs, dry) or told()["stops"]:
            print("停下来报", flush=True)
            return False
        rows = reached()
        want, n = [] if dry else fs.refill(rows), n + 1
        print(f"走到了的 {sum(rows.values())}/{len(rows)}；接着补 {want}", flush=True)
    return True


def dee(dry=False):
    """D：16 次问话各问 3 遍，同一份请求。"""
    if not dry:
        ready_to_pay()
    from cerebel.evaluation import upper_fix_run as fr
    from cerebel.evaluation.upper_flow import Outlet
    book = till()
    out, path = fr.fake_outlet(book) if dry else Outlet(book, "fix"), BASE / "ding/D.jsonl"
    Q = [load_json(BASE / "requests" / (p.split("/")[0] + "_" + Path(p).stem + ".json")) for p, *_ in fx.SIXTEEN if not dry or p in FEW]
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(x["k"], x["r"]) for x in map(json.loads, path.read_text().splitlines()) if not x["error"]} if path.exists() else set()

    def ask(job):
        k, r = job
        q = Q[k]
        for again in (False, True):                                 # 连不上补问一遍
            a = out.ask(q["system"], [tuple(v) for v in q["history"]], q["text"], q["images"], q["schema"], f"D/{k}/{r}{'/again' * again}")
            if not a.error or book.told()["stops"]:
                break
        return {"k": k, "r": r, "src": q["src"], "raw": a.raw, "error": a.error, "again": again, **a.more()}
    with ThreadPoolExecutor(TALKING) as pool, open(path, "a") as f:
        for x in pool.map(ask, [(k, r) for r in range(fx.AGAIN) for k in range(len(Q)) if (k, r) not in done]):
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
            f.flush()
    X = {(x["k"], x["r"]): x for x in map(json.loads, path.read_text().splitlines())}
    plain = [{"号": f"{k}-{r}", "原话": said(X[k, r]["raw"])} for k, r in sorted(X) if not X[k, r]["error"]]
    (BASE / "ding/D_words.json").write_text(dump(plain))            # 不带判断的，给别人判
    print(f"D：{len(X)} 次，连不上的 {sum(bool(x['error']) for x in X.values())}", flush=True)
    return not told()["stops"] and len(plain) == len(Q) * fx.AGAIN


def said(raw):
    """给人的话；不合格式的为空。"""
    try:
        return json.loads(raw)["to_person"]
    except (TypeError, ValueError, KeyError):
        return None


# ======================================================================
# 报表
# ======================================================================
def report(n_jobs, dry=False):
    if not dry:
        batch.need_clean()
        for x in ("yi/report.json", "gates/one_two.json", "gates/seal_after.json"):
            passed(x)
    T = [t for p in sorted((BASE / "plans").glob("ding*.json")) for t in load_json(p)["tasks"]]
    fixed, fresh, say, bad, rows, sent = fixed_(), fresh_of(T), words(), [], [], []
    for t in T:
        rec = hs.load(BASE / t["path"])
        regions, num, nums, B, system = fixed
        x = fs.talk_one(rec, t, regions, num, nums, B, fresh, system)
        bad += [(t["path"], *b) for b in x["bad"] + fed(say, rec, x)]
        rows.append(x["row"])
        sent += [(no, t["path"]) for a in rec["meta"]["asks"] for no in a.get("till") or ()]
    book = told()
    D = [json.loads(x) for x in (BASE / "ding/D.jsonl").read_text().splitlines()]
    probes = 0 if dry else 1
    sent += [(no, f"D/{x['k']}/{x['r']}") for x in D for no in x["till"]]
    bad += [("账", "号", "有的发送没有记在哪一局，或者两次用了同一个号")] * (len({no for no, _ in sent}) != len(sent) or len(sent) + probes != book["calls"])
    bad += [("账", "模型名", "、".join(book["models"]))] * (len(book["models"]) != 1)
    marks = load_json(BASE / "ding/D_marks.json") if (BASE / "ding/D_marks.json").exists() else None
    got = fs.judge(rows, None if marks is None else [m["判"] == fs.PROMISE for m in marks])
    rep = {"commit": batch.head(), "checks_ok": not bad, "bad": bad[:100], "rows": rows, "D": D, "marks": marks, "criteria": got, "till": book}
    batch.write_new({BASE / "report/report.json": dump(rep)})
    print(f"丁：{len(rows)} 局，核对{'全过' if not bad else f'没过 {len(bad)}：{bad[:6]}'}", flush=True)
    if not bad:
        print(json.dumps(got, ensure_ascii=False), flush=True)
    return not bad


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(BASE))
    ap.add_argument("--jobs", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {c: sub.add_parser(c) for c in ("seal", "pace", "yi", "replay", "check", "dry", "probe", "ding", "dee", "report", "till", "worker", "again", "same", "threads")}
    P["seal"].add_argument("when", choices=("before", "after"))
    P["worker"].add_argument("part")
    P["worker"].add_argument("i", type=int)
    P["worker"].add_argument("n", type=int)
    P["worker"].add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE, n = Path(a.out), a.jobs or JOBS
    if BASE.resolve() == Path(fx.OUT).resolve():
        raise SystemExit(f"{fx.OUT} 已经封存，只读：小补写在 {SMALL}，走一小遍写在仓库外")
    if a.cmd == "worker":
        return worker(a.part, a.i, a.n, a.dry)
    if a.cmd == "dry" and BASE.resolve() == Path(fx.OUT).resolve():
        raise SystemExit("走一小遍要写在仓库外：给 --out")
    do = {"seal": lambda: seal(a.when), "pace": lambda: pace(n), "yi": lambda: yi(n), "replay": lambda: replay(n), "check": lambda: check(n), "dry": lambda: dry_replay(TALKING) and ding(TALKING, True) and dee(True) and report(n, True), "probe": probe, "ding": lambda: ding(a.jobs or TALKING), "dee": dee, "report": lambda: report(n), "till": lambda: bool(told()), "again": lambda: again(n), "same": lambda: compare_same(n), "threads": lambda: threads(n)}
    sys.exit(0 if do[a.cmd]() else 1)


if __name__ == "__main__":
    main()
