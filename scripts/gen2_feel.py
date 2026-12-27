"""继续时把手感还回去（I）的运行入口。设计、判据、登记见 docs/gen2/resume_feel.md，写死的数在 evaluation/feel_design.py。

    python scripts/gen2_feel.py synth           # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_feel.py run old         # 33 个回归：开关关着，重跑「停、继续、换、取消」乙的 C，和旧记录逐列比 → old/report.json
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_feel；verify 会核）
    python scripts/gen2_feel.py run a           # A 不停，900 回合；上面两样没过就拒绝
    python scripts/gen2_feel.py alive           # 只拿 A 首次成立的步，算哪些到点还在做 → alive.json；不打印做成多少
    python scripts/gen2_feel.py run cde         # C、D、E，只跑存盘的那些
    python scripts/gen2_feel.py run zero        # 门槛设成 0 的 E，每条指令一个，不进分母
    python scripts/gen2_feel.py replay          # 每一局 E，从第一次采样起离线重算到换过的那一口 → replay/；要和跑批用同一块显卡
    python scripts/gen2_feel.py verify          # 先核设计第 6 节，有一条不过就停、不看成败；都过了才算分，另写的脚本重算一遍对得上，才出表 → main/

输出在 runs/gen2_feel/（--out 换目录），不覆盖已有的；跑批的办法见 evaluation/batch.py：几批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import feel_design as fd
from cerebel.evaluation import feel_stats as fs
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE = Path(fd.OUT)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_feel")
AGAIN = Path(__file__).with_name("gen2_feel_recount.py")
AFTER = {"old": (), "a": ("old",), "cde": ("old", "a"), "zero": ("old", "a", "cde")}      # 哪几批要先跑完
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


# ======================================================================
# 清单、分母
# ======================================================================
def on_of():
    p = BASE / "alive.json"
    if not p.exists():
        raise SystemExit("到点还在做哪些，还没有算")
    x = load_json(p)
    if x["commit"] != load_json(BASE / "a/plan.json")["commit"]:
        raise SystemExit("分母不是从这一批算的")
    return x["alive"]


def moved(rec):
    """C 停完，手心和停以前比挪的是不是正好 0。"""
    t, P = rec["meta"]["t"], rec["state_eef_pos"]
    return bool((P[t + fd.HOLD] != P[t]).any())


def pick_zero():
    """门槛 0 的：每条指令里到点还在做、手挪的不是正好 0 的，编号最小的那个。"""
    out = []
    for k in range(len(fd.CAPS)):
        for e in sorted(int(x.split("_")[1]) for x in on_of() if x.startswith(f"{k}_")):
            p = BASE / "cde" / f"steps/C_i{k:02d}_ep{e:03d}.npz"
            if not p.exists():
                raise SystemExit(f"cde 少了 {p.name}")
            if moved(hs.load(p)):
                out.append(fd.key(k, e))
                break
    return out


def tasks_of(name):
    return fd.tasks(name, {"a": lambda: None, "old": lambda: load_json(Path(fd.OLD) / "basic.json")["alive"], "cde": on_of, "zero": pick_zero}[name]())


def ended_of(path):
    """只读一个数：谓词首次成立的任务步，没有就是 None。"""
    with np.load(path) as z:
        return json.loads(str(z["meta"]))["first"]


def alive(n_jobs=14):
    batch.need_clean()
    plan = load_json(BASE / "a/plan.json")
    if plan["tasks"] != json.loads(json.dumps(tasks_of("a"))) or batch.missing(BASE / "a", plan["tasks"]):
        raise SystemExit("a 还没有跑全，或者清单不对")
    with Pool(n_jobs) as pool:
        ends = pool.map(ended_of, [BASE / "a" / t["file"] for t in plan["tasks"]], chunksize=16)
    on = [fd.key(t["instr"], t["episode"]) for t, e in zip(plan["tasks"], ends) if fd.alive(e, t["t"])]
    batch.write_new({BASE / "alive.json": dump({"commit": plan["commit"], "u_seed": fd.U_SEED, "alive": on})})
    print("到点还在做的编号已存盘，以后一个都不再筛")
    return True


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
    if name != "old" and not (load_json(BASE / "old/report.json")["passed"] if (BASE / "old/report.json").exists() else False):
        raise SystemExit("33 个回归还没有过")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": fd.DESIGN_SHA256, "tasks": tasks_of(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name != "old" or old_same())


def old_same():
    """33 个回归和旧记录逐列比 → 全相同没有；写 old/report.json。"""
    plan, bad, steps = load_json(BASE / "old/plan.json"), [], 0
    for t in plan["tasks"]:
        rec = hs.load(BASE / "old" / t["file"])
        d = fs.same_as_old(rec, hs.load(Path(fd.OLD) / "cd" / t["file"]))
        d += ["换过"] if any(x["lent"] for x in rec["meta"]["feeds"]) else []
        bad += [f"{t['file']}：{d[:5]}"] if d else []
        steps += len(rec["action_cmd"])
    text = f"33 个回归：{len(plan['tasks'])} 个、{steps:,} 步，和旧记录不同的 {len(bad)} 个 {bad[:3] or ''}"
    p = BASE / "old/report.json"
    if not p.exists():
        batch.write_new({p: dump({"passed": not bad and len(plan["tasks"]) == 33, "commit": plan["commit"], "n": len(plan["tasks"]), "steps": steps, "bad": bad})})
    print(text)
    return not bad


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import feel as fl
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.pause import PauseLog
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    if len(specs) != len(fd.CAPS) or [s["task_id"] for s in specs] != list(fd.SCENE) or any(specs[k]["text"] != TEXT[k] for k in SOURCES):
        raise SystemExit("指令与编号、场景对不上")
    scene, at, demos = None, None, None
    for t in todo:
        t0, k = time.time(), t["instr"]
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at, demos = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"], None
        if k == fd.DEMO and demos is None:
            demos = sg.demo_starts(scene, kit.cfg)
        starts = demos if k == fd.DEMO else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
        if len(starts) != fd.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(starts)} 个起点，应为 {fd.STARTS}")
        init, desc, fixtures = starts[t["start"]]
        log = PauseLog(scene)
        r, full = fl.run(scene, kit, t, specs[k]["text"], [s["goal"] for s in specs], init, fixtures, log)
        meta = dict(info, batch=name, **t, **{a: b for a, b in r.items() if a not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=desc, fixtures="random" if fixtures is None else "demo", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        batch.save_once(out / t["file"], {**log.arrays(meta), **full}, i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# E 离线重算
# ======================================================================
def replay(n_jobs=8):
    """另开几个进程，把每一局 E 从第一次采样起重算到继续以后的那一口 → 全都逐位相同没有。"""
    batch.need_clean()
    needs()
    plan = load_json(BASE / "cde/plan.json")
    if plan["commit"] != batch.head() or batch.missing(BASE / "cde", plan["tasks"]):
        raise SystemExit("cde 还没有跑完，或者不在同一个提交上")
    out = BASE / "replay"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    out.mkdir(parents=True)
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "replayer", str(i), str(n_jobs), "--out", str(BASE)], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=open(out / f"worker{i}.log", "w"), stderr=subprocess.STDOUT) for i in range(n_jobs)]
    codes = [p.wait() for p in procs]
    rows = [json.loads(x) for i in range(n_jobs) if (out / f"rows{i}.jsonl").exists() for x in open(out / f"rows{i}.jsonl")]
    bad = [f"{r['file']}：{x}" for r in rows for x in r["bad"]]
    want = sorted(t["file"] for t in plan["tasks"] if t["arm"] == "E")
    ok = not any(codes) and not bad and sorted(r["file"] for r in rows) == want
    batch.write_new({out / "report.json": dump({"passed": ok, "commit": plan["commit"], "n": len(rows), "chunks": sum(r["n"] for r in rows), "bad": bad, "codes": codes})})
    print(f"离线重算 {len(rows)} 局 E、{sum(r['n'] for r in rows):,} 口，不同的 {len(bad)}，{time.time() - t0:.0f} 秒", *bad[:5], sep="\n")
    return ok


def replayer(i, n):
    from cerebel.evaluation.feel_replay import recompute
    kit, specs, _ = batch.rig()
    todo = [t for t in load_json(BASE / "cde/plan.json")["tasks"] if t["arm"] == "E"][i::n]
    with open(BASE / f"replay/rows{i}.jsonl", "w") as f:
        for t in todo:
            k, bad = recompute(hs.load(BASE / "cde" / t["file"]), kit, kit.encode(specs[t["instr"]]["text"]))
            f.write(json.dumps({"file": t["file"], "n": k, "bad": bad}, ensure_ascii=False) + "\n")


# ======================================================================
# 核对
# ======================================================================
def digests(seeds, device):
    """{种子: 刚设成这个种子的随机流的摘要}。要和中间层用同一种设备：显卡和 CPU 的随机流内部状态不一样。"""
    import torch

    from cerebel.evaluation.redirect import digest
    return {s: digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


def fresh_of(device=None):
    seeds = [t["seed"] for t in fd.tasks("a")]
    if device is not None:
        return digests(seeds, device)
    with get_context("spawn").Pool(1) as one:                       # 另起进程用显卡：这个进程后面还要 fork
        return one.apply(digests, (seeds, "cuda"))


def words():
    """另拼五样要的：每条指令的向量、名字的向量。只读模型文件里存的，不建模型、不用显卡。"""
    import torch

    from cerebel.envs.libero import instruction_specs
    from cerebel.evaluation import handoff_design as hd
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    return [np.asarray(vec[s["text"]]) for s in instruction_specs()], {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def feeds_of(rec, say):
    """这个记录每次采样喂的，和另拼的逐位比 → 问题。"""
    import torch

    from cerebel.config import Config
    from cerebel.evaluation.feel_replay import feeds_check
    torch.set_num_threads(1)
    return feeds_check(rec, torch.from_numpy(say[0][rec["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())


def load(name, plan, t):
    """读一个记录并核来源 → (记录或 None, 问题)。"""
    p = BASE / name / t["file"]
    if not p.exists():
        return None, [f"{name}/{t['file']} 没有"]
    rec = hs.load(p)
    want = {**json.loads(json.dumps(t)), "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name, "fixtures": "demo" if t["instr"] == fd.DEMO else "random", "far": t.get("far", fd.FAR), "turn": fd.TURN}
    return rec, [f"{name}/{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]


def check_group(plans, U, on, fresh, say, ident):
    """同一个编号的几支 → 一份小结。say：另拼五样要的（words）。"""
    k, e = ident
    R, bad = {}, []
    for name in ("a", "cde"):
        for t in plans[name]["index"].get(ident, ()):
            R[t["arm"]], x = load(name, plans[name], t)
            bad += x
    if bad:
        return {"bad": bad, "wrong": [], "fed": [], "count": {}, "steps": {}, "row": None}
    n, wrong = fs.group_check(R, U, fd.key(k, e) in on, fresh)
    fed = [f"#{k} {e} 号 {w} {x}" for w, r in R.items() for x in feeds_of(r, say)]
    n["feeds"] = sum(len(r["meta"]["feeds"]) for r in R.values())
    n["lent"] = sum(x["lent"] for r in R.values() for x in r["meta"]["feeds"])
    late = [w for w, r in R.items() if r["meta"]["first"] is not None and fs.done_row(r) != r["meta"]["first"] + (fd.HOLD if w in "CE" else 0)]
    wrong += [f"{late} 谓词第一次成立的那一行，和任务步加上停的步数对不上"] if late else []
    n["rows"] = sum(r["meta"]["first"] is not None for r in R.values())
    return {"bad": [], "wrong": [f"#{k} {e} 号 {x}" for x in wrong], "fed": fed, "count": n, "steps": {w: len(r["action_cmd"]) for w, r in R.items()}, "row": None if wrong or fed else fs.row_of(R)}


def check_zero(plans, say, t):
    """门槛 0 的一个：真走了不换那一支，喂的全是真的，整条和 C 一样。"""
    rec, bad = load("zero", plans["zero"], t)
    if bad:
        return bad
    mine = [x for x in plans["cde"]["tasks"] if x["arm"] == "C" and (x["instr"], x["episode"]) == (t["instr"], t["episode"])]
    c, bad = load("cde", plans["cde"], mine[0]) if mine else (None, ["没有现成的 C 可比"])
    if bad:
        return [f"门槛 0 {t['file']}：{x}" for x in bad]
    s = rec["meta"]["stops"]
    d = ([] if len(s) == 1 and s[0]["why"] == fs.FAR and not s[0]["used"] and s[0]["mm"] > 0 else [f"没有走不换那一支 {s}"]) + fs.alike(rec, c) + feeds_of(rec, say)
    return [f"门槛 0 {t['file']}：{x}" for x in d]


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def again(rep, extra=()):
    """另写的脚本从原始记录重算 → 和报表不同的项。"""
    p = subprocess.run([sys.executable, str(AGAIN), str(BASE), *extra], capture_output=True, text=True)
    if p.returncode:
        return [f"另写的脚本出错：{p.stderr[-500:]}"], 0
    a, b = json.loads(json.dumps(fs.numbers(rep), default=lambda v: v.item())), json.loads(p.stdout)
    close = lambda x, y: x is not None and y is not None and abs(x - y) < 1e-9 if isinstance(x, float) or isinstance(y, float) else x == y
    return [f"{k} 只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：报表 {a[k]}，另算 {b[k]}" for k in a if k in b and not close(a[k], b[k])], len(a)


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


def verify(n_jobs=14, device=None, say=None, golden=golden_same, extra=()):
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    plans, bad = {}, []
    for name in fd.BATCHES:
        plan = plans[name] = load_json(BASE / name / "plan.json")
        if plan["tasks"] != json.loads(json.dumps(tasks_of(name))):
            bad.append(f"{name}/plan.json 的清单与设计、存盘的分母不同")
        index = plan["index"] = {}
        for t in plan["tasks"]:
            index.setdefault((t["instr"], t["episode"]), []).append(t)
        there, want = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}, {t["file"] for t in plan["tasks"]}
        bad += [f"{name}：多出来或者少了 {sorted(there ^ want)[:3]}"] if there != want else []
    old, back = load_json(BASE / "old/report.json"), load_json(BASE / "replay/report.json")
    if len({p["commit"] for p in plans.values()} | {old["commit"], back["commit"]}) != 1:
        bad.append("几批不在同一个提交上")
    fresh, say, on = fresh_of(device), say or words(), set(on_of())
    U = np.random.default_rng(fd.U_SEED).random((len(fd.CAPS), 400))      # 随机表另外重新生成，不读存的那份
    ids = [(k, e) for k in range(len(fd.CAPS)) for e in range(fd.count(k))]
    with Pool(n_jobs) as pool:
        got = pool.map(partial(check_group, plans, U, on, fresh, say), ids, chunksize=4)
        zero = [x for g in pool.map(partial(check_zero, plans, say), plans["zero"]["tasks"], chunksize=1) for x in g]
    bad += [x for r in got for x in r["bad"]]
    wrong, fed, n, steps = [x for r in got for x in r["wrong"]], [x for r in got for x in r["fed"]], Counter(), Counter()
    for r in got:
        n.update(r["count"])
        steps.update(r["steps"])
    has = lambda *w: not bad and not any(any(y in x for y in w) for x in wrong)
    gold, about = golden()
    lack = [k for k in range(len(fd.CAPS)) if k not in {t["instr"] for t in plans["zero"]["tasks"]}]
    known = ("停点", "分母", "前缀", "停的 80 步", "随机流", "没有剩下的动作", "没有换的 E", "那一行")
    es = sum(t["arm"] == "E" for t in plans["cde"]["tasks"])
    items = [("7. 齐全，和存盘的分母一个不多、一个不少；同一个提交，没有未提交的改动；模型、种子、起点", not bad, f"{sum(len(p['tasks']) for p in plans.values()):,} 个记录，提交 {plans['a']['commit'][:7]}，问题 {len(bad)}"),
             ("1. 开关关着：33 个旧的 C 重跑，和旧记录逐列相同；golden 10 组不变", old["passed"] and gold, f"{old['n']} 个、{old['steps']:,} 步，不同 {len(old['bad'])}；golden {about}"),
             ("2. 同编号几支到第 t 步逐位相同，C 和 E 停的 80 步也相同；重算那一次同一次随机流；t 是 8 的倍数时 D 和 A 整条一样", has("前缀", "停的 80 步", "随机流", "没有剩下的动作"), f"前缀 {n['prefix']:,} 步，停的 {n['hold']:,} 步，随机流 {n['noise']:,} 次，D 和 A 整条相同 {n['D 和 A 整条相同']} 对"),
             ("3. 每一次真正喂给模型的五样，和从记录另拼的逐位相同；换过的正好是 E 继续以后的第一口；真的历史没有变", not bad and not fed, f"{n['feeds']:,} 次采样，换过 {n['lent']:,} 次，不同 {len(fed)}"),
             ("4. E 从第一次采样起离线重算到继续以后的第一口，每一口逐位相同", back["passed"] and back["n"] == es, f"{back['n']:,} 局、{back['chunks']:,} 口，不同 {len(back['bad'])}"),
             ("5. 停点由重新生成的随机表另算；分母由 A 的逐步记录另算", has("停点", "分母"), f"{len(ids):,} 个编号"),
             ("6. 挪太多没换的，E 和 C 整条一样；门槛设成 0 的也真走了不换那一支", has("没有换的 E") and not zero, f"正式批里没有换的 {n['没有换的']} 个；门槛 0 的 {len(plans['zero']['tasks'])} 个，不同 {len(zero)}" + (f"；没找到的指令 {lack}，没验到" if lack else "")),
             ("抬离的截止：谓词第一次成立的那一行 = 任务步 + 停的步数", has("那一行"), f"{n['rows']:,} 个做成的记录"),
             ("别的：每个记录自己前后对得上", not bad and all(any(y in x for y in known) for x in wrong), f"{sum(steps.values()):,} 步，问题 {len(wrong)}")]
    if bad or wrong or fed or zero or not all(ok for _, ok, _ in items):
        return refuse(items, bad + wrong + fed + zero)
    rows = [r["row"] for r in got]
    rep = fs.report(rows)
    differ, count = again(rep, extra)
    items.append(("7. 另写的脚本从原始记录重算报表里的每一个数", not differ, f"{count} 个数，不同 {len(differ)}"))
    if differ:
        return refuse(items, [f"有 {len(differ)} 个数对不上（不列出来：核对没过，不看成败）", *[x.split("：")[0] for x in differ]])
    use = [cost("old", old["steps"]), cost("a", steps["A"]), cost("cde", steps["C"] + steps["D"] + steps["E"])]
    text = ["# 继续时把手感还回去（I）", "", "## 核对（设计第 6 节）", "", *item_table(items), *fs.lines(rep), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    batch.write_new({BASE / "main/report.json": dump({"passed": rep["passed"], "commit": plans["a"]["commit"], "report_commit": batch.head(), "items": plain(items), **rep, "rows": rows}), BASE / "main/report.md": "\n".join(text) + "\n"})
    print("\n".join(text), f"全部的表见 {BASE / 'main/report.md'}", sep="\n")
    return True


# ======================================================================
# 合成检查、假批次
# ======================================================================
SMALL = {"MANY": 60, "FEW": 15, "STARTS": 5, "DRAWS": 400, "ENOUGH": 10, "OLD_N": 1}      # 故意弄错时用缩小的规模


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_one(root, name, commit, t):
    from cerebel.evaluation import feel_synth as syn
    info = {"git_commit": commit, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "batch": name, "fixtures": "demo" if t["instr"] == fd.DEMO else "random", "scene_name": "假的", "start_desc": f"起点 {t['start']}"}
    make = lambda: syn.scene_of(t["instr"], t["episode"], need=250.0 if name == "old" else None)      # 旧的停点是照旧的随机表：让它都停得成
    save(Path(root) / name / t["file"], syn.play(t, make()), **info)
    if name == "old":
        save(Path(fd.OLD) / "cd" / t["file"], syn.play_old(t, make()), **dict(info, git_commit="旧的", batch="cd"))


def fake_batch(pool, name):
    T, commit = tasks_of(name), batch.head()
    pool.starmap(fake_one, [(str(BASE), name, commit, t) for t in T], chunksize=4)
    (BASE / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": commit, "ckpt_sha256": "x", "ema": "y"}))
    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(T)}))


def fake_replay():
    """假批次里的离线重算：用假的策略，从头算到继续以后的那一口。"""
    import torch

    from cerebel.evaluation import feel_synth as syn
    from cerebel.evaluation.feel_replay import recompute
    rows = []
    for t in load_json(BASE / "cde/plan.json")["tasks"]:
        if t["arm"] == "E":
            rec = hs.load(BASE / "cde" / t["file"])
            kit = syn.kit_of(syn.Follow(rec))
            k, bad = recompute(rec, kit, torch.from_numpy(syn.VEC[syn.ps.TEXTS[t["instr"]]]))
            rows.append({"n": k, "bad": bad})
    bad = [x for r in rows for x in r["bad"]]
    (BASE / "replay").mkdir()
    (BASE / "replay/report.json").write_text(json.dumps({"passed": not bad, "commit": batch.head(), "n": len(rows), "chunks": sum(r["n"] for r in rows), "bad": bad}))


def fake(root, scale=None, n_jobs=14, spoil=True):
    """假批次从头走完：回归 → A → 分母 → C、D、E → 门槛 0 → 离线重算 → 核对、报表、重算；再故意弄错一处，核对都要停下、不写报表。scale：缩小的规模。→ [(名称, 过不过, 说明)]"""
    global BASE
    import contextlib
    import io

    from cerebel.evaluation import feel_synth as syn
    from cerebel.evaluation import stopgo_b_design as gd
    keep, const = BASE, {k: getattr(fd, k) for k in (*SMALL, "OLD")}
    more = [y for k, v in (scale or {}).items() if k != "OLD_N" for y in (f"--{k.lower()}", str(v))]
    say = [syn.VEC[t] for t in syn.ps.TEXTS], None
    ok = lambda **kw: verify(n_jobs, "cpu", say, lambda: (True, "假的"), more, **kw)
    BASE, out, said, starts = Path(root), [], io.StringIO(), gd.STARTS
    for k, v in {**(scale or {}), "OLD": str(Path(root) / "旧的")}.items():
        setattr(fd, k, v)
    gd.STARTS = fd.STARTS                                           # 重抽的程序在 stopgo_b_stats，认那边的
    try:
        (BASE / "synth").mkdir(parents=True, exist_ok=True)
        (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
        with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
            Path(fd.OLD).mkdir()
            (Path(fd.OLD) / "basic.json").write_text(json.dumps({"alive": [fd.key(k, e) for k in range(len(fd.CAPS)) for e in (3, 8, 11, 20)]}))
            fake_batch(pool, "old")
            old_same()
            fake_batch(pool, "a")
            alive(n_jobs)
            quiet = said.getvalue()
            fake_batch(pool, "cde")
            fake_batch(pool, "zero")
        fake_replay()
        x = load_json(BASE / "old/report.json")
        if not x["bad"]:
            (BASE / "old/report.json").write_text(json.dumps(dict(x, passed=True)))      # 缩小的规模不到 33 个
        caught = spoils(ok) if spoil else {}
        with contextlib.redirect_stdout(said):
            went = ok()
        text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-3000:]
        rep = load_json(BASE / "main/report.json") if went else None
        n = sum(1 for _ in BASE.rglob("*.npz"))
        out.append((f"假批次从头走完报表（{n:,} 个假记录）", went and all(x in text for x in ("## 判据", "## 预测", "并排", "## 每条指令", "## 手抬离盘子", "## 手指又被顶弯", "## 停的时候", "## 开销")) and len(rep["predictions"]) == 11 and "做成" not in quiet, "核对、评分、另写的脚本重算都走通；算分母的时候不露成败" if went else text))
        if spoil:
            out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(caught.values()), f"{len(caught)} 种，没停下的 {[k for k, v in caught.items() if not v]}：" + "、".join(caught)))
    finally:
        BASE, gd.STARTS = keep, starts
        for k, v in const.items():
            setattr(fd, k, v)
    return out


def spoils(ok):
    """→ {弄错了什么: 停下了没有}。每种改完试一遍，再改回来。"""
    import contextlib
    import io
    from unittest import mock

    from cerebel.evaluation import feel_synth as syn
    got, T = {}, load_json(BASE / "cde/plan.json")["tasks"]
    raw = lambda name, t: BASE / name / t["file"]

    def attempt(what, paths=(), change=lambda: None, patch=contextlib.nullcontext):
        was = {p: p.read_bytes() for p in paths}
        change()
        try:
            with contextlib.redirect_stdout(io.StringIO()), patch():
                went = ok()
        except SystemExit:
            went = False
        got[what] = not went and not (BASE / "main").exists()
        shutil.rmtree(BASE / "main", ignore_errors=True)            # 没停下的会写出报表：在临时目录里，删掉再试下一种
        for p, b in was.items():
            p.write_bytes(b)

    def record(name, t, f):
        def change():
            rec = hs.load(raw(name, t))
            f(rec)
            save(raw(name, t), rec)
        return [raw(name, t)], change

    def rewrite(p, f):
        def change():
            x = load_json(p)
            f(x)
            p.write_text(json.dumps(x))
        return [p], change
    long = lambda t: len(hs.load(raw("cde", t))["action_cmd"]) > t["t"] + fd.HOLD + 20
    e = next(t for t in T if t["arm"] == "E" and t["instr"] == fd.PUSH and long(t))
    c, d = (next(t for t in T if t["arm"] == w and (t["instr"], t["episode"]) == (e["instr"], e["episode"])) for w in "CD")
    a, z = next(t for t in load_json(BASE / "a/plan.json")["tasks"] if (t["instr"], t["episode"]) == (e["instr"], e["episode"])), load_json(BASE / "zero/plan.json")["tasks"][0]
    tiny = lambda v: np.nextafter(v, np.inf)
    lent = lambda r: next(x for x in r["meta"]["feeds"] if x["lent"])
    attempt("E 停的时候的状态", *record("cde", e, lambda r: r["state_obj_pos"].__setitem__((e["t"] + 7, 0, 0), tiny(r["state_obj_pos"][e["t"] + 7, 0, 0]))))
    attempt("C 的停住命令", *record("cde", c, lambda r: r["action_cmd"].__setitem__((c["t"] + 7, 1), r["action_cmd"][c["t"] + 7, 1] + 1e-6)))
    attempt("D 到停点以前的命令", *record("cde", d, lambda r: r["action_cmd"].__setitem__((0, 0), tiny(r["action_cmd"][0, 0]))))
    attempt("E 重算那次的随机流", *record("cde", e, lambda r: next(x for x in r["meta"]["samples"] if x["step"] == e["t"] + fd.HOLD + 1).update(noise="x")))
    attempt("E 第一口喂的手感", *record("cde", e, lambda r: lent(r).update(proprio="x")))
    attempt("E 第二口也换了", *record("cde", e, lambda r: r["meta"]["feeds"][r["meta"]["feeds"].index(lent(r)) + 1].update(lent=True)))
    attempt("另存的五样", *record("cde", e, lambda r: r["fed_objects"].__setitem__((0, 0, 0), tiny(r["fed_objects"][0, 0, 0]))))
    attempt("另存的整口动作", *record("cde", d, lambda r: r["fed_action"].__setitem__((0, 0), tiny(r["fed_action"][0, 0]))))
    attempt("真的历史", *record("cde", e, lambda r: r["meta"]["samples"][-1].update(hist="x")))
    attempt("记下手挪了多少", *record("cde", e, lambda r: r["meta"]["stops"][0].update(mm=r["meta"]["stops"][0]["mm"] + 1)))
    attempt("A 的谓词", *record("a", a, lambda r: r["own"].__setitem__(2, 1 - r["own"][2])))
    attempt("没有提交干净", *record("cde", d, lambda r: r["meta"].update(git_dirty=True)))
    attempt("少一个回合", [raw("cde", c)], raw("cde", c).unlink)
    attempt("门槛 0 的没走不换那一支", *record("zero", z, lambda r: r["meta"]["stops"][0].update(used=True, why=None)))
    attempt("门槛 0 的和 C 不同", *record("zero", z, lambda r: r["action_cmd"].__setitem__((-1, 0), tiny(r["action_cmd"][-1, 0]))))
    attempt("离线重算没有过", *rewrite(BASE / "replay/report.json", lambda x: x.update(passed=False)))
    attempt("33 个回归没有过", *rewrite(BASE / "old/report.json", lambda x: x.update(passed=False)))
    attempt("不在同一个提交上", *rewrite(BASE / "replay/report.json", lambda x: x.update(commit="别的")))
    k = fd.key(e["instr"], e["episode"])
    attempt("分母改了，清单没改", *rewrite(BASE / "alive.json", lambda x: x["alive"].remove(k)))
    here = [raw("cde", t) for t in (c, d, e)]

    def drop():                                                     # 分母看了结局：清单、分母、文件都跟着改，只能靠 A 的记录另算
        rewrite(BASE / "alive.json", lambda x: x["alive"].remove(k))[1]()
        rewrite(BASE / "cde/plan.json", lambda x: x.update(tasks=[t for t in x["tasks"] if fd.key(t["instr"], t["episode"]) != k]))[1]()
        for p in here:
            p.unlink()
    attempt("分母看了结局，少一个", [BASE / "alive.json", BASE / "cde/plan.json", *here], drop)

    def later():                                                    # 停点看了结局：几支的停点都改成别的，清单也改
        for name in ("a", "cde"):
            rewrite(BASE / f"{name}/plan.json", lambda x: [t.update(t=t["t"] + 1) for t in x["tasks"] if fd.key(t["instr"], t["episode"]) == k])[1]()
        for name, t in (("a", a), ("cde", c), ("cde", d), ("cde", e)):
            record(name, t, lambda r: r["meta"].update(t=r["meta"]["t"] + 1))[1]()
    attempt("停点看了结局，晚一步", [BASE / "a/plan.json", BASE / "cde/plan.json", raw("a", a), *here], later)
    row = fs.row_of
    peek = lambda R: (lambda r: {**r, "touch": r["touch"] and (r["episode"] % 2 == 0 or not r["success"].get("C", False))})(row(R))
    attempt("分组看了结局", patch=lambda: mock.patch.object(fs, "row_of", peek))
    attempt("数抬离时把任务步当成了环境步", patch=lambda: mock.patch.object(fs, "lifted", syn._task_steps(fs.lifted)))
    attempt("想推用了实发的命令", patch=lambda: mock.patch.object(fs, "MM", 49.0))
    return got


def synth():
    from cerebel.evaluation import feel_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", SMALL)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# I：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "alive", "replay", "verify", "worker", "replayer")}
    for p in parsers.values():
        p.add_argument("--out", default=fd.OUT)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    for c in ("run", "worker"):
        parsers[c].add_argument("batch", choices=fd.BATCHES)
    for c in ("worker", "replayer"):
        parsers[c].add_argument("i", type=int)
        parsers[c].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    if a.cmd == "replayer":
        return replayer(a.i, a.n)
    sys.exit(0 if (run(a.batch, a.jobs) if a.cmd == "run" else {"synth": synth, "alive": alive, "replay": replay, "verify": verify}[a.cmd]()) else 1)


if __name__ == "__main__":
    main()
