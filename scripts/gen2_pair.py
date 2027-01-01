"""碗也靠看（Y）的运行入口。设计、判据、登记见 docs/gen2/pair.md，跑批用的数在 evaluation/pair_design.py；核对那边的清单、门槛从设计原文和登记里读（pair_stats.py）。

    python scripts/gen2_pair.py share         # 图的编码两样共用一份，许不许用：X 存下的两局画面，各算各的看两遍、共用的看一遍 → logs/share.json；没有这个文件不许开跑
    python scripts/gen2_pair.py ref           # 示教第 0 帧 48 张 → ref/
    python scripts/gen2_pair.py tables        # 三张表：参考点、碗盘子的朝向、别的东西的老地方 → src/cerebel/evaluation/pair_places.json，单独提交一次
    python scripts/gen2_pair.py synth         # 合成检查：手算例，故意弄错，假批次从头走完报表再弄坏
    python scripts/gen2_pair.py run old       # 照这个次序：old、time；offsets（碗、盘子开局就挪的真值，滑的向量从它们读）、truth、ideal、check；pair、gone_bowl、gone_plate、none_bowl、none_plate
    python scripts/gen2_pair.py gate old      # old、time 跑完：核老编号、钟，估要多久、显存硬盘要多少
    python scripts/gen2_pair.py gate one      # 真值、完美的眼睛、check 跑完：先核，再判关一的六样；核对没做完以前只印过没过
    python scripts/gen2_pair.py verify        # 从头核，出五条判据和全部报表 → report/
    python scripts/gen2_pair.py stopped       # 关一没过停下的：把已经跑了的各批核完，六样的数和分母写进 report/，没跑的写未评
    python scripts/gen2_pair.py figs          # 照登记写死的挑图 → report/figs/
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_pair/<哪一次>，每次提交以后各录一次；verify 会核）

输出在 runs/gen2_pair/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录、示教数据只读，用以前、用完以后各核一遍。中断了用同一条命令续跑：先把已有的逐个读一遍，坏的挪开留着。核对全过以前不露判据的数，也不露放成、说对了几局。
跑完以后只改过核对这一边，加了一处写死的例外（docs/gen2/pair.md“跑完以后加的例外”）：跑的那几个函数没有变，verify 自己核；合成检查重做的那一次在 synth_837/。
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pair_design as yd
from cerebel.evaluation import pair_stats as yt
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation.batch import load_json
from cerebel.perception.look import FILES, WEIGHTS

BASE = Path(yd.OUT)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", ["runs/refactor_golden/gen2_shape/closing", *(f"runs/refactor_golden/gen2_pair/{x}" for x in ("registered", "code", "tables", "release"))]
ELSE = Path(__file__).with_name("gen2_pair_recount.py")
TABLES = yd.PLACES.parent
DESKTOP = ("gnome-remote-desktop", "gnome-shell", "Xorg", "Xwayland")      # 系统自己的桌面程序；计时的时候别的一个都不许有
SLOWER = 9.21 / 5.03                                                # 三个进程一起看图，每局的秒数 ÷ 单进程计时每局的，照 W、X
MINE_C = ((12.9, -0.2, -30.9), (2.2, 0.2, -8.1))                    # 设计第 8 节第 5 条：小克离线量的，差超过 3 毫米就停
# 跑完以后加的例外（Jingqi 2027-01-01 批的）：逐步那边写死在复算脚本的 LET 里；报表里只许这三个数两边不同，而且把那一局的盘子换成存下的以后要一个都不剩
LET = ("/各支/盘子开局就挪 看图/盘子/差/最大", "/各支/盘子开局就挪 看图/盘子/绕竖轴量出来的飘了/最大", "/看图五格/盘子/绕竖轴量出来的飘了/最大")
CHECKS = {"scripts/gen2_pair.py", "scripts/gen2_pair_recount.py", "src/cerebel/evaluation/pair_synth.py"}      # 只管核对的三个文件；这一个里跑的那几个函数另核
RUNS = ("alike", "share", "decided", "ref", "measured", "tables_", "run", "start", "launch", "worker", "processes", "family", "seconds", "quiet_enough", "timed", "offset_of", "plan_of", "room", "lacking", "sound", "card", "strangers", "NEED", "DESKTOP", "tame", "dump")
SYNTHS = ("synth", "synth_837")                                     # 合成检查：跑以前的那一次，加了例外以后重做的那一次
table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", c] for a, ok, c in items])
dump = lambda x: json.dumps(tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def tame(x):
    """能写进 JSON 的样子：数组变列表，空值变 null，精确分数写成 "分子/分母"。"""
    if isinstance(x, dict):
        return {str(k): tame(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tame(v) for v in x]
    if isinstance(x, Fraction):
        return f"{x.numerator}/{x.denominator}"
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def digest_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else "没有"


def sealed():
    """旧记录照封存清单逐个核，清单自己、示教的两个文件也核 → (问题, 几个文件)。"""
    bad, many = [], len(yd.DATA)
    with Pool(8) as pool:
        for path, (n, own) in yd.SEALS.items():
            want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
            wrong, many = sum(a != b for a, b in zip(pool.map(digest_of, want, chunksize=64), want.values())), many + len(want)
            bad += [f"{path}：{x}" for x, no in (("清单自己变了", own != digest_of(path)), (f"有 {len(want)} 个，应为 {n}", len(want) != n), (f"变了或者没有的 {wrong} 个", wrong)) if no]
        bad += [f"{p} 变了" for p, got in zip(yd.DATA, pool.map(digest_of, yd.DATA)) if got != yd.DATA[p]]
    return bad, many


def weights():
    """看图模型的权重，照 V 登记的逐个重算校验值 → 问题。"""
    from huggingface_hub import snapshot_download
    bad = []
    for k in ("gdino", "sam"):
        repo, version = WEIGHTS[k]
        try:
            d = Path(snapshot_download(repo, revision=version, allow_patterns=list(FILES), token=False, local_files_only=True))
        except Exception as e:
            bad.append(f"{k} 没有：{type(e).__name__}")
            continue
        bad += [f"{k}/{f} 不对" for f, s in pd.WEIGHTS[k][1].items() if digest_of(d / f) != s]
    return bad


def same_but_places(commit, to="HEAD"):
    """从那次提交到现在，src、scripts 里除了三张表那个 JSON，逐字节相同。"""
    got = subprocess.run(["git", "diff", "--name-only", commit, to, "--", "src", "scripts"], capture_output=True, text=True, cwd=ROOT)
    return got.returncode == 0 and set(got.stdout.split()) <= {str(yd.PLACES.relative_to(ROOT))}


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT)


def running(text):
    """入口脚本的文字 → {跑的那几个函数: 它的文字}。"""
    import ast
    out = {}
    for n in ast.parse(text).body:
        name = n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else None
        if name in RUNS:
            out[name] = ast.get_source_segment(text, n)
    return out


def only_checks(commit):
    """从几批的那次提交到现在，src、scripts 里只改过核对那一边，跑的那几个函数逐字没变；那次提交的合成检查是过了的 → 问题。"""
    changed, was = git("diff", "--name-only", commit, "HEAD", "--", "src", "scripts"), git("show", f"{commit}:scripts/gen2_pair.py")
    if changed.returncode or was.returncode:
        return [f"没有提交 {commit}"]
    bad = [f"跑完以后改过 {f}" for f in changed.stdout.split() if f not in CHECKS]
    a, b = running(was.stdout), running(git("show", "HEAD:scripts/gen2_pair.py").stdout)
    bad += [f"跑的那几个函数变了：{k}" for k in RUNS if k not in a or a[k] != b.get(k)]
    first = load_json(BASE / SYNTHS[0] / "report.json")
    return bad + ([] if first["passed"] and same_but_places(first["commit"], commit) else ["开跑以前的合成检查不是这一份代码的"])


def synth_at():
    """最近一次合成检查的报告。"""
    return next((p for p in (BASE / d / "report.json" for d in reversed(SYNTHS)) if p.exists()), BASE / SYNTHS[0] / "report.json")


# ======================================================================
# 编码共用
# ======================================================================
def alike(got):
    """三遍 → (许不许用, 逐项)。许用：三遍两样的圈、分数逐位相同；第 0 张两样都找到，第 50、120 张真的只重开了那一样。"""
    one, rest, items = got["各算的一"], {k: v for k, v in got.items() if k != "各算的一"}, []
    for name, two in rest.items():
        same = len(one) == len(two) and all(np.array_equal(a["rings"], b["rings"]) and np.array_equal(a["scores"], b["scores"], equal_nan=True) for a, b in zip(one, two))
        items.append([f"{name}和各算的头一遍，两样的圈、分数逐位相同", bool(same), f"{sum(len(a['rings']) for a in two)} 张"])
    found = all(all(v["found"]) for p in got.values() for v in p)
    items.append(["第 0 张两样都按名字找到", found, "；".join(f"{k} {[v['found'] for v in p]}" for k, p in got.items())])
    want = [[n, w] for n, w in sorted(yd.REOPEN.items())]
    opened = all([b[:2] for b in p[0]["boxes"][1:]] == want and all(np.isfinite(np.asarray(b[2], float)).all() for b in p[0]["boxes"][1:]) for p in got.values())
    items.append([f"头一局第 {'、'.join(map(str, yd.REOPEN))} 张各只重开一样，框不空，三遍用同一个", opened, str([b[:2] + [np.asarray(b[2], float).tolist()] for b in one[0]["boxes"][1:]])])
    return all(ok for _, ok, _ in items), items


def share():
    from cerebel.evaluation import pair_run as yr
    batch.need_clean()
    bad, _ = sealed()
    if bad or weights() or (BASE / "logs/share.json").exists():
        raise SystemExit("；".join(bad) or "已经定过了，或者权重变了：不覆盖")
    frames, told = [], []
    for k in (yd.LONG, yd.SHORT):
        with np.load(f"{yd.X}/memory/{k}.npz") as z:
            frames.append({"rgb": z["rgb"], "depth": z["depth"]})
        told.append({"局": k, "张": len(frames[-1]["rgb"])})
    got = yr.three_times(frames, sys.stdout)
    use, items = alike(got)
    batch.save_once(BASE / "logs/share_passes.npz", {f"{i}_{j}_{k}": v[k] for i, p in enumerate(got.values()) for j, v in enumerate(p) for k in ("rings", "scores", "ms")}, 0)
    said = {"use": use, "commit": batch.head(), "items": items, "frames": told, "MB": {k: [round(v["memory"] / 2 ** 20, 1) for v in p] for k, p in got.items()}, "一张几毫秒": {k: [round(float(np.median(v["ms"][1:])), 1) for v in p] for k, p in got.items()}}
    batch.write_new({BASE / "logs/share.json": dump(said)})
    print("\n".join(table(items)), f"\n{'许用' if use else '不许用，各算各的'}；{json.dumps({k: said[k] for k in ('MB', '一张几毫秒')}, ensure_ascii=False)}", sep="\n")
    return True


def decided():
    p = BASE / "logs/share.json"
    if not p.exists():
        raise SystemExit("编码共用不共用还没有定（logs/share.json）：不许开跑")
    return bool(load_json(p)["use"])


# ======================================================================
# 示教第 0 帧、三张表
# ======================================================================
def ref():
    import h5py

    from cerebel.evaluation import pair_run as yr
    batch.need_clean()
    bad = sealed()[0] + weights()
    if bad:
        raise SystemExit("；".join(bad))
    use = decided()
    rig = yr.Rig()
    with open(BASE / "logs/eye_ref.log", "a") as log, h5py.File(yd.RAW, "r") as raw:
        rig.eye(log, use, np.zeros((2, 3)))
        demos = yr.Demos(rig)
        for d in yd.demos():
            p = BASE / yd.ref_path(d)
            if p.exists():
                continue
            g = raw["data"][d]
            arrays, said = demos.shoot(np.array(g["states"][0]), g.attrs["model_file"])
            batch.save_once(p, arrays | {"meta": np.array(json.dumps(said | {"demo": d, "git_commit": batch.head()}, ensure_ascii=False))}, 0)
        rig.close()
    kinds = {d: [int(np.load(BASE / yd.ref_path(d))[f"{w}_why"][0]) for w in yt.WHAT] for d in yd.demos()}
    blind = {d: k for d, k in kinds.items() if any(k)}
    print(f"示教第 0 帧 {len(kinds)} 张；没看清的 {blind or '没有'}")
    return not blind and len(kinds) == 48


def measured():
    """三张表：o 从 ref 的报告读（c 给的是 0，报的就是 o），原点、朝向、别的东西从训练用的数据读。"""
    import h5py

    from cerebel.obs.libero_goal import mean_quat
    names = yd.demos()
    with h5py.File(yd.STATES, "r") as f:
        g = f[yd.SKILL]
        first = {k: np.array([g[d][k][0] for d in names], float) for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")}
    eye = [np.load(BASE / yd.ref_path(d)) for d in names]
    o = np.array([[z[f"{w}_pos"][0] for w in yt.WHAT] for z in eye])
    gap = 1000 * (first["obj_pos"][:, [yt.BOWL, yt.PLATE]] - o)
    quat = [mean_quat(first["obj_quat"][:, i]).tolist() for i in range(4)]
    return {"条": [Path(yd.ref_path(d)).stem for d in names], "c": gap.mean(0).tolist(), "散": gap.std(0).tolist(), "Q0": [quat[yt.BOWL], quat[yt.PLATE]], "obj_quat": quat, **{k: first[k].mean(0).tolist() for k in ("obj_pos", "site_pos", "fixture_qpos")}, "从哪来": yd.DATA}


def places_item(said):
    """三张表：另写的脚本从存下的圈和那一刻的状态重算；ref 摆的就是原始文件的第 0 帧，读出来的就是训练用的；和小克离线量的差不超过 3 毫米 → 一项。"""
    import h5py
    p = subprocess.run([sys.executable, str(ELSE), str(BASE), "--tables", str(TABLES), "--places"], capture_output=True, text=True)
    say = "5. 三张表（参考点、朝向、老地方）：另写的脚本从存下的示教圈和状态重算，相同；摆的是原始文件的第 0 帧，状态和训练用的相同；参考点和小克离线量的，每一项差不超过 3 毫米"
    if p.returncode:
        return [say, False, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}"]
    other, bad = json.loads(p.stdout), []
    bad += [] if other["条"] == said["条"] and len(said["条"]) == 48 else ["条数"]
    near = lambda a, b, tol: np.abs(np.array(a) - np.array(b)).max() < tol
    bad += [k for k, unit, tol in (("c", 1, 1e-3), ("散", 1, 1e-3), ("Q0", 1, 1e-9), ("obj_quat", 1, 1e-9), ("obj_pos", 1000, 1e-6), ("site_pos", 1000, 1e-6), ("fixture_qpos", 1, 1e-12)) if not near(np.array(other[k]) * unit, np.array(said[k]) * unit, tol)]
    with h5py.File(yd.RAW, "r") as raw, h5py.File(yd.STATES, "r") as f:
        for d in yd.demos():
            z, g = np.load(BASE / yd.ref_path(d)), f[yd.SKILL][d]
            bad += [] if np.array_equal(z["flat"], raw["data"][d]["states"][0]) and all(np.array_equal(z[f"state_{k}"], g[k][0]) for k in yt.st.KEYS) else [d]
    far = float(np.abs(np.array(said["c"]) - np.array(MINE_C)).max())
    bad += [] if far <= 3 else ["参考点和小克的差超过 3 毫米"]
    show = lambda v: "、".join(f"{x:.2f}" for x in v)
    return [say, not bad, f"碗 {show(said['c'][0])}（48 条之间散 {show(said['散'][0])}），盘子 {show(said['c'][1])}（散 {show(said['散'][1])}）毫米；和小克的最多差 {far:.2f} {bad[:4] or ''}"]


def tables_():
    batch.need_clean()
    if yd.PLACES.exists():
        raise SystemExit(f"{yd.PLACES} 已存在，不覆盖")
    lack = [d for d in yd.demos() if not (BASE / yd.ref_path(d)).exists()]
    if lack:
        raise SystemExit(f"ref 还差 {len(lack)} 张")
    said = measured()
    item = places_item(said)
    print("\n".join(table([item])))
    if item[1]:
        yd.PLACES.write_text(dump(said))
        print(f"写好了：{yd.PLACES.relative_to(ROOT)}。单独提交一次再往下")
    return item[1]


# ======================================================================
# 跑
# ======================================================================
plan_of = lambda b: BASE / b / "plan.json"
NEED = {"old": (), "time": ("part old",), "offsets": ("gate old",), "truth": ("part offsets",), "ideal": ("part truth",), "check": ("part ideal",), **dict.fromkeys(("pair", *yd.GONE, *yd.NONE), ("gate one",))}      # 开跑以前要先有的


def room():
    return sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file())


def lacking(name):
    b, jobs = yd.part(name)
    return batch.missing(BASE / b, jobs)


def sound(jobs, out):
    """接着跑以前，已有的逐个读一遍；读不出来的挪开留着 → 挪开的。"""
    broken = []
    for t in jobs:
        p = out / t["file"]
        if p.exists():
            try:
                yt.load(p)
            except Exception:
                q = p.with_name(p.name + f".broken{int(time.time())}")
                p.rename(q)
                broken.append(str(q))
    return broken


def card(what="compute-apps=pid,process_name,used_memory", kind="query-"):
    return [x.strip() for x in subprocess.run(["nvidia-smi", f"--{kind}{what}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()]


strangers = lambda said, mine=(): [x for x in said if not any(d in x for d in DESKTOP) and int(x.split(",")[0]) not in mine]


def before_run(commit=None):
    """每次开跑以前：合成检查过了、代码没变，几批同一个提交，编码共用定了、三张表量了，那以后代码没有动过 → 问题。"""
    if not yd.PLACES.exists():
        return ["三张表还没有量"]
    p = synth_at()
    if not p.exists() or not load_json(p)["passed"]:
        return ["合成检查还没有过"]
    bad = [] if batch.same_code(load_json(p)["commit"]) else ["合成检查之后改过代码：先重做"]
    bad += [f"几批要在同一个提交上跑：现在的提交和 {b} 的不同" for b in yd.BATCHES if plan_of(b).exists() and load_json(plan_of(b))["commit"] != (commit or batch.head())]
    decided()
    early = {load_json(BASE / "logs/share.json")["commit"], *(yt.load(BASE / yd.ref_path(d))["meta"]["git_commit"] for d in yd.demos() if (BASE / yd.ref_path(d)).exists())}
    return bad + ([] if all(same_but_places(c, commit or "HEAD") for c in early) else ["编码共用、示教第 0 帧以后，改过三张表以外的代码：先重做"])


def run(name, n_jobs=None):
    batch.need_clean()
    bad = before_run()
    for need in NEED[name]:
        kind, w = need.split()
        g = BASE / f"gate_{w}.json"
        if kind == "gate" and not (g.exists() and load_json(g)["passed"]):
            bad.append(f"{w} 那一关还没有过")
        if kind == "part" and lacking(w):
            bad.append(f"{w} 还没有跑完")
    if name == "time" and strangers(card()):
        bad.append(f"显卡上有别的程序：{strangers(card())}")
    if not bad:
        old, n = sealed()
        bad = old + weights() + (["输出超过 10 GB：停"] if room() > yd.FULL_DISK else [])
        print(f"旧记录、示教数据 {n:,} 个文件{'没有变' if not old else old}", flush=True)
    if bad:
        raise SystemExit("；".join(bad))
    b, jobs = yd.part(name)
    from cerebel.evaluation import handoff_design as hd
    plan = {"batch": b, "commit": batch.head(), "design_sha256": yd.DESIGN_SHA256, "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "ema": hd.CKPT_EMA, "weights": {k: WEIGHTS[k][1] for k in ("gdino", "sam")}, "share": decided(), "places": digest_of(yd.PLACES), "hand": digest_of(yd.HAND), "tasks": yd.tasks(b)}
    if name == "time":
        return timed(plan, jobs)
    return start(name, b, jobs, plan, n_jobs)


def start(name, b, jobs, plan, n_jobs=None):
    out = BASE / b
    if plan_of(b).exists():
        if load_json(plan_of(b)) != json.loads(json.dumps(plan)):
            raise SystemExit(f"{plan_of(b)} 与这次的提交或清单不同：不能接着跑，也不覆盖")
        broken = sound(jobs, out)
        print(f"已有的读了一遍，坏的挪开了 {len(broken)} 个 {broken}", flush=True)
    else:
        batch.write_new({plan_of(b): json.dumps(plan, ensure_ascii=False, indent=1)})
        broken = []
    todo = batch.missing(out, jobs)
    if not todo:
        return True
    g = yd.group(jobs[0])
    return launch(name, b, g, len(todo), 1 if name == "time" else min(n_jobs or yd.JOBS[g], yd.JOBS[g], len(todo)), plan["commit"], broken)


def launch(name, b, g, many, n, commit, broken):
    out, t0, most, done = BASE / b, time.time(), [0], threading.Event()
    before = card()

    def look():
        while not done.wait(3):
            most[0] = max(most[0], int(card("gpu=memory.used")[0]))
    watcher = threading.Thread(target=look, daemon=True)
    watcher.start()
    print(f"{name}：还差 {many} 局；提交 {commit[:7]}；{n} 个进程", flush=True)
    procs = []
    for i in range(n):
        with open(out / f"worker_{name}{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--out", str(BASE), "worker", name, str(i), str(n)], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in procs]
    done.set()
    watcher.join()
    left = len(lacking(name))
    with open(out / "queue.jsonl", "a") as f:
        f.write(json.dumps({"part": name, "group": g, "wall": round(time.time() - t0, 1), "jobs": n, "ran": many - left, "left": left, "codes": codes, "commit": commit, "card before": before, "card most": most[0], "broken": broken, "bytes": room()}) + "\n")
    print(f"{name}：{time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 局；整张显卡最多 {most[0]} MB{'，超过 21 GB：下一批少开一个' if most[0] > yd.FULL_CARD else ''}；输出一共 {room() / 1e9:.2f} GB", flush=True)
    return not left and not any(codes) and room() <= yd.FULL_DISK


def worker(name, i, n):
    from cerebel.evaluation import pair_run as yr
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    b, jobs = yd.part(name)
    out, g = BASE / b, yd.group(jobs[0])
    todo = [t for t in jobs[i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    rig = yr.Rig()
    with open(out / f"eye_{name}{i}.log", "a") as log:
        if g == "eye":
            rig.eye(log, decided())
        for t in todo:
            if room() > yd.FULL_DISK:
                raise SystemExit("输出超过 10 GB：停")
            t0 = time.time()
            arrays, told, rgb = yr.run(rig, kit, specs, yd.located(t, BASE))
            who = {**{k: v for k, v in told.items() if k not in t}, **info, **t, "ema_after": weights_digest(kit.policy.state_dict()), "pid": os.getpid(), "seconds": round(time.time() - t0, 2)}
            if rgb is not None and not (out / "full" / Path(t["file"]).name).exists():
                batch.save_once(out / "full" / Path(t["file"]).name, {"rgb": rgb}, i)
            batch.save_once(out / t["file"], {**arrays, "meta": np.array(json.dumps(who, ensure_ascii=False))}, i)
            print(t["file"], flush=True)                            # 核对之前不看成败
        rig.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 计时：机器要空着
# ======================================================================
def processes():
    """{进程号: (父进程, 用掉的时间片, 名字)}。"""
    out = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            s = Path(f"/proc/{p}/stat").read_text()
        except OSError:
            continue
        r = s[s.rindex(")") + 2:].split()
        out[int(p)] = (int(r[1]), int(r[11]) + int(r[12]), s[s.index("(") + 1:s.rindex(")")])
    return out


def family(P, root):
    mine, more = {root}, {root}
    while more:
        more = {p for p, v in P.items() if v[0] in mine} - mine
        mine |= more
    return mine


def seconds():
    """每秒一行：{时刻, 别的程序合起来占几个核, 别的里最忙的三个, 我这一串进程}。整台机器忙的核减去自己这一串的。"""
    hz = os.sysconf("SC_CLK_TCK")

    def busy():
        v = list(map(int, Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]))
        return sum(v) - v[3] - v[4]
    a, A, t = busy(), processes(), time.time()
    while True:
        time.sleep(max(0.0, t + 1 - time.time()))
        b, B, u = busy(), processes(), time.time()
        mine = family(B, os.getpid())
        own = sum(B[p][1] - A.get(p, (0, 0))[1] for p in mine if p in B)
        top = sorted(((round((v[1] - A[p][1]) / hz / (u - t), 2), v[2]) for p, v in B.items() if p in A and p not in mine), reverse=True)[:3]
        yield {"t": time.strftime("%H:%M:%S", time.localtime(u)), "others": round(max((b - a - own) / hz / (u - t), 0), 2), "top": top, "mine": mine}
        a, A, t = b, B, u


def quiet_enough(before, during, foreign):
    """两段平均都不到 CORES 个核，跑的时候显卡上没有别的计算程序 → (空不空, 要写进结果的)。"""
    told = {name: {"平均": round(float(np.mean(v)), 2), "最多": max(v), "超过的秒数": sum(x > yd.CORES for x in v), "秒": len(v)} for name, v in (("开跑前", before), ("跑的时候", during))}
    return all(x["平均"] < yd.CORES for x in told.values()) and not foreign, told | {"显卡上别的": foreign}


def timed(plan, jobs):
    """开跑前看一分钟，不空就不开跑；跑的时候每秒记一次，不空的那一遍改名留着，不算。"""
    before, watch = [], seconds()
    for _ in range(yd.WATCH):
        before.append(next(watch)["others"])
    if np.mean(before) >= yd.CORES or strangers(card()):
        print(f"机器不空：这一分钟别的程序平均占 {np.mean(before):.2f} 个核，显卡上别的 {strangers(card()) or '没有'}。没有开跑，等空了再来")
        return False
    during, foreign, done, out = [], [], threading.Event(), BASE / yd.TIME

    def look():
        for i, s in enumerate(watch):
            during.append(s["others"])
            if i % 5 == 0:
                foreign.extend(x for x in strangers(card(), s["mine"]) if x not in foreign)
            rows.append({k: v for k, v in s.items() if k != "mine"})
            if done.is_set():
                return
    rows, thread = [], threading.Thread(target=look, daemon=True)
    thread.start()
    ok = start(yd.TIME, yd.TIME, jobs, plan)
    done.set()
    thread.join()
    empty, told = quiet_enough(before, during, foreign)
    (out / "busy.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "busy.json").write_text(dump({"空": empty, **told}))
    print(f"机器{'是空的' if empty else '不空：这一遍作废'}：{json.dumps(told, ensure_ascii=False)}")
    if not empty:
        k = 1 + sum(1 for _ in BASE.glob("time_void*"))
        out.rename(BASE / f"time_void{k}")
        print(f"挪到 time_void{k}/ 留着；等空了用同一条命令重跑")
    return ok and empty


# ======================================================================
# 核对
# ======================================================================
RULES = (("齐全", "齐全：照登记的清单，每个文件都在；编号、种子、起点、提交、模型，镜像的设施，长度，编码共用没有，送给眼睛的手是那一步报的"), ("摆法", "碗、盘子开局就挪的，方向是登记那张表里同编号的，照次序试；别的格不挪"),
         ("只动了它", "1. 开局就挪的，和同编号原位的第 0 帧比：挪的那样正好多出登记的那段（差不到 0.1 毫米），别的不动；原位时正挨着的许变 2 毫米，逐个列"),
         ("滑", "1. 滑的向量都是同编号开局就挪·真值登记的那个；真的滑了哪几步，由执行过的命令另推，逐步相同；每一段是向量的十分之一，别的没动"),
         ("老编号", "1. 三格真值的老编号，和 X 的真值那支整局（含停住的 20 步）逐位相同：整份状态、实发的命令、策略给的命令、采样的步、随机数、报的事"), ("喂真值", "2. 眼睛开着、喂真值的，和真值那支整局逐位相同"),
         ("收到的", "3. 真值没漏：中间层每一步真正收到的七项，手自己的是环境报的；听眼睛的，奶酪、酒瓶、标记点、开度逐位等于老地方，别的就是存下的那一份；看真值的原样"), ("送过什么", "3. 送给眼睛的只有图、深度、标定、名字、外框、参考点、手自己的；它的进程里没有不该有的模块；开的是 Y 的眼睛"),
         ("用眼睛", "3. 看图真的在用眼睛：每一步碗、盘子那两行都不是真的，状态写的是那五种"), ("两个拿起来", "8. 两个“拿起来”、两个“头一次张爪”：真的照场景的状态另推，中间层认的照它收到的另推，都和记下来的相同"),
         ("接触", "裁判直接读的接触，和子步记录器最后一个小拍的逐步相同"), ("谓词", "裁判读的谓词，和逐步记录、几何对得上：成立的时候碗离真盘子不到 3 厘米、不比它低"), ("藏", "半路没了的：碗在第 11 步、盘子在真的拿起来的下一步，一次藏走，别的没动；以后不动，画面里一个像素都没有"), ("没动", "一开始就没有的：一步都没有动，报对了是哪一样，画面里没有它"))
old_path = lambda p: p
walked = lambda x: not x["batch"].startswith("none")


def offset_of(x):
    """这个编号登记的滑的向量；那一局没有就是 None。"""
    p = Path(yd.located({"vector": yt.vector_of(x)}, BASE)["vector"])
    if not p.exists():
        return None
    with np.load(p) as z:
        return json.loads(str(z["meta"]))["placed"]["offset"]


def check_one(plans, x):
    """一局：照清单核到底，再数成一行。遇到不过的接着核。"""
    num, n, owed, bad, name, more = yt.rules(), Counter(), Counter(), [], x["path"], {}
    p, b, w, c = BASE / name, x["batch"], x["arm"], x["cell"]
    moved, slides = c in ("bowl", "moved") and b != "old", c in ("reach", "slide")
    owed.update({"齐全 局": 1, "摆法 局": walked(x), "只动了它 局": moved, "滑 局": slides, "老编号 局": x["old"] is not None, "喂真值 局": w == yt.FED, "收到的 局": walked(x), "送过什么 局": yt.eyed(x), "用眼睛 局": w == yt.PAIR, "两个拿起来 局": walked(x), "接触 局": walked(x), "谓词 局": walked(x), "藏 局": b.startswith("gone"), "没动 局": b.startswith("none")})
    if not p.exists():
        return {"n": n, "owed": owed, "bad": [("齐全", name, "没有")], "row": None}
    rec = yt.load(p)

    def did(rule, got, steps=None, unit="步"):
        bad.extend((rule, name, v) for v in got)
        n[f"{rule} 局"] += 1
        if steps is not None:
            n[f"{rule} {unit}"] += steps
    did("齐全", yt.sourced(rec, x, plans[b]))
    if walked(x):
        did("摆法", yt.placed_right(rec, x))
    if moved:
        here = BASE / f"main/steps/here_truth_ep{x['episode']:03d}.npz"
        got, more["挨着"] = yt.only_moved(rec, x, yt.load(here), num) if here.exists() else (["同编号的原位没有"], [])
        did("只动了它", got)
    if slides:
        v = offset_of(x)
        got, pieces = yt.slid_right(rec, x, v) if v else (["开局就挪·真值那一局没有"], 0)
        did("滑", got, pieces, "段")
    if x["old"]:
        did("老编号", yt.as_same(rec, yt.load(old_path(x["old"]))), len(rec["flat"]) - 1)
    if w == yt.FED:
        twin = BASE / f"main/steps/{c}_truth_ep{x['episode']:03d}.npz"
        did("喂真值", yt.st.as_twin(rec, yt.load(twin)) if twin.exists() else ["真值那一局没有"], len(rec["flat"]) - 1)
    if yt.eyed(x):
        did("送过什么", yt.told_right(rec, x), len(rec["eye_a"]), "张")
    if w == yt.PAIR:
        got, many = yt.uses_eye(rec, x)
        did("用眼睛", got, many)
    if "given" in rec:
        wrong, many = yt.received(rec, x, yd.places())
        did("收到的", [f"第 {k} 步" for k in wrong[:3]], many)
        did("两个拿起来", yt.twice_right(rec, x))
        wrong, many = yt.st.touched(rec)
        did("接触", [f"第 {k + 1} 步" for k in wrong[:3]], many)
        won, O = rec["judge"][:, 0], rec["state_obj_pos"][1:]
        own = rec["own"][rec["held"] == 0] == 1
        far = np.hypot(*(O[:, 0] - O[:, 3])[:, :2].T)
        did("谓词", (["和逐步记录不同"] if not np.array_equal(won[:len(own)], own) else []) + (["成立的时候碗不在盘子上"] if (won & ((far > 0.031) | (O[:, 0, 2] < O[:, 3, 2] - 0.001))).any() else []), len(won))
    if b.startswith("gone"):
        did("藏", yt.hidden(rec, x, num))
    if b.startswith("none"):
        did("没动", yt.never_moved(rec, x))
    late = yt.behind(rec, num) if b == "time" else None
    looked = np.any([rec[f"{v}_looked"] for v in yt.WHAT], 0) if b == "time" else None
    return {"n": n, "owed": owed, "bad": bad, "row": yt.brief(rec, x, num), "late": late, "sec": (rec["eye_sec"], looked) if b == "time" else None, "more": more.get("挨着", [])}


def audit(X, n_jobs):
    """→ (问题, 核了多少, 应核多少, 各行, 计时那几局的, 原位时正挨着的)。"""
    plans = {b: load_json(plan_of(b)) for b in {x["batch"] for x in X}}
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_one, plans), X, chunksize=2)
    add = lambda k: sum((r[k] for r in res), Counter())
    return [b for r in res for b in r["bad"]], add("n"), add("owed"), [r["row"] for r in res if r["row"]], [(r["late"], r["sec"]) for r in res if r.get("late")], [v for r in res for v in r.get("more", ())]


def items_of(bad, n, owed, rules=RULES):
    """每一条：有没有问题，核够没有，核到的是 0 就算没过。"""
    out = []
    for rule, say in rules:
        mine, k = [b for b in bad if b[0] == rule], f"{rule} 局"
        counted = "、".join(f"{v:,} {c.split()[1]}" for c, v in n.items() if c.split()[0] == rule)
        out.append([say, not mine and n[k] == owed[k] > 0 and all(v > 0 for c, v in n.items() if c.split()[0] == rule), f"{counted or '一局都没核到'}{'' if n[k] == owed[k] else f'，应核 {owed[k]:,} 局'} {[f'{p} {v}' for _, p, v in mine[:3]] or ''}"])
    return out


def clock_told(timed_):
    """计时 → 另报的各样。"""
    late, many = (sum(v) for v in zip(*(a for a, _ in timed_)))
    sec, looked = (np.concatenate([s[i][1:] for _, s in timed_]) for i in range(2))
    ms = 1000 * sec
    return {"第 0 张（两样都找，连做模板）": yt.spreads(1000 * np.array([s[0][0] for _, s in timed_])), "平常的": yt.spreads(ms[~looked]), "按名字重找的": yt.spreads(ms[looked]) if looked.any() else "没有考到", "晚于钟": [late, many]}


def alone():
    """计时那一批：单进程，机器空着。"""
    lone, busy = queue_of("time"), BASE / "time/busy.json"
    told = load_json(busy) if busy.exists() else {}
    void = [load_json(p / "busy.json") for p in sorted(BASE.glob("time_void*"))]
    return ["11. 计时那一批单进程，开跑前、跑的时候机器都是空的（别的程序平均不到 3 个核，显卡上没有别的）；不空的那几遍留着", told.get("空") is True and len(lone) == 1 and all(q["jobs"] == 1 and not strangers(q["card before"]) for q in lone), f"{json.dumps(told, ensure_ascii=False)}；作废的 {len(void)} 遍 {json.dumps(void, ensure_ascii=False) if void else ''}"]


queue_of = lambda b: [json.loads(v) for v in (BASE / b / "queue.jsonl").read_text().splitlines()]


def gate_old(n_jobs=14):
    """正式开跑以前：老编号、钟，再估要多久。不看放成、说对。"""
    X = [x for x in yt.registered() if x["batch"] in ("old", "time")]
    bad, n, owed, _, timed_, _ = audit(X, n_jobs)
    told = clock_told(timed_)
    late, many = told["晚于钟"]
    lone = [yt.load(BASE / x["path"])["meta"]["seconds"] for x in X if x["batch"] == "time"]
    pace = {"eye": float(np.mean(lone)) * SLOWER, "blind": sum(q["wall"] * q["jobs"] for q in queue_of("old")) / 30}
    much = {"eye": 700, "blind": 1000}
    hours = (pace["eye"] * much["eye"] / yd.JOBS["eye"] + pace["blind"] * much["blind"] / yd.JOBS["blind"]) / 3600
    size = {g: float(np.mean([(BASE / x["path"]).stat().st_size for x in X if x["batch"] == b])) for g, b in (("eye", "time"), ("blind", "old"))}
    disk = (room() + sum(size[g] * much[g] for g in much)) / 1e9 + 0.5
    most = max(q["card most"] for b in ("old", "time") for q in queue_of(b))
    fits = ["估正式的：不到 2 小时，不到 10 GB", hours < yd.HOURS and disk < 10, f"约 {60 * hours:.0f} 分钟（看图的一局 {pace['eye']:.1f} 进程秒，别的 {pace['blind']:.1f}），约 {disk:.2f} GB；到现在显存最多见过 {most} MB"]
    clock = ["11. 钟没有写快：计时的 10 局，当场量的（两样一起）从 0 排队，赶不上写死的到手步的不超过 1%", len(timed_) == 10 and many > 0 and Fraction(late, many) <= yt.rules().behind, f"{late} / {many:,} 张；平常的中位 {told['平常的'].get('中位', float('nan')):.1f} 毫秒"]
    names = ("齐全", "摆法", "滑", "老编号", "收到的", "送过什么", "用眼睛", "两个拿起来", "接触", "谓词")
    return gate("old", [*items_of(bad, n, owed, [r for r in RULES if r[0] in names]), clock, alone(), fits], {"clock": told, "hours": hours, "disk": disk, "pace": pace})


FIRST = ("old", "time", "main", "check")


def first_list():
    """关一以前跑了的那几批。"""
    return [x for x in yt.registered() if x["batch"] in FIRST and not (x["batch"] == "main" and x["arm"] == yt.PAIR)]


def gate_one(n_jobs=14):
    """关一：先核，再判六样。核对没做完以前只印过没过；数另存在 gate_one.json 里，核对全过以后才拿出来。"""
    X = first_list()
    bad, n, owed, rows, timed_, _ = audit(X, n_jobs)
    names = ("齐全", "摆法", "只动了它", "滑", "老编号", "喂真值", "收到的", "送过什么", "用眼睛", "两个拿起来", "接触", "谓词")
    items = items_of(bad, n, owed, [r for r in RULES if r[0] in names])
    other, err = recount(X)
    items.append(["4. 另写的脚本逐步重算（这几批）", other is not None and not other["逐步"]["不同"] and other["逐步"]["局"] == len(X), f"{other['逐步']['局']:,} 局、{other['逐步']['步']:,} 步、{other['逐步']['张']:,} 张 {other['逐步']['不同'][:3] or ''}" if other else err])
    six = yt.gate_one(rows, [sum(v) for v in zip(*(a for a, _ in timed_))]) if len(rows) == len(X) else []
    items.append(["4. 关一的六样，另写的脚本算的相同", bool(six) and other is not None and yt.st.leaves(tame(six)) == yt.st.leaves(tame(other["关一"])), ""])
    checked = all(ok for _, ok, _ in items)
    print("\n".join(table(items)), "", sep="\n")
    if not checked:
        print("核对没有全过：停。关一没有判")
        return False
    passed = all(ok for _, ok, _ in six)
    print("关一（只看过没过）：", *[f"  {'过' if ok else '没过'}  {a}" for a, ok, _ in six], f"关一{'过了，接着跑' if passed else '没过：停，不往下跑；用 stopped 把已经跑了的核完再看数'}", sep="\n")
    (BASE / "gate_one.json").write_text(dump({"passed": passed, "six": six, "items": items}))
    return passed


def gate(name, items, more):
    passed = all(ok for _, ok, _ in items)
    print("\n".join(table(items)), f"\n这一关{'全过' if passed else '没有全过：停'}", sep="\n")
    if passed:
        (BASE / f"gate_{name}.json").write_text(dump({"passed": True, "items": items, **more}))
    return passed


def fifty(arm):
    """重画、乱码的 50 局：五格的 800～809。"""
    return [t for t in yd.tasks(yd.MAIN) if t["arm"] == arm and t["episode"] in yd.FIRST]


HELD = {}


def redraw_one(t):
    from cerebel.evaluation import plate as pl
    stage = HELD["stage"] = HELD.get("stage") or pl.Stage()
    path = str(BASE / yd.path(t))
    rec, whole = yt.load(path), BASE / "main/full" / Path(path).name
    stage.open({"cell": "here", "source": path})
    rgb = np.load(whole)["rgb"] if whole.exists() else None
    who = [pl.LAYERS.index(k) for k in ("akita_black_bowl_1", "plate_1")]
    bad, most, apart = [], 0, 0
    for n in range(len(rec["eye_a"])):
        s = stage.shoot(n)
        bad += [f"{t['file']} 第 {n} 张 {w}" for w, ok in (("深度", pl.digest(s["depth"]) == rec["eye_depth_sha"][n]), *((f"{v}的真轮廓", np.array_equal(np.packbits(s["who"] == k), rec[f"{v}_truth"][n])) for v, k in zip(yt.WHAT, who))) if not ok]
        apart += pl.digest(s["rgb"]) != rec["eye_rgb_sha"][n]
        if rgb is not None:
            most = max(most, int(np.abs(rgb[n].astype(int) - s["rgb"]).max()))
            bad += [] if pl.digest(rgb[n]) == rec["eye_rgb_sha"][n] else [f"{t['file']} 第 {n} 张整张彩色和摘要不同"]
    return bad, len(rec["eye_a"]), 0 if rgb is None else len(rgb), most, apart


def redrawn():
    with get_context("spawn").Pool(4, set_base, (str(BASE),)) as pool:
        res = pool.map(redraw_one, fifty(yd.PAIR), chunksize=1)
    bad, frames, colour, most = [b for r in res for b in r[0]], sum(r[1] for r in res), sum(r[2] for r in res), max(r[3] for r in res)
    return "画的就是那一刻：看图五格的 800～809 照存下的状态另开场景重画，深度、两样的真轮廓逐张相同；800、801 整张彩色最多差 1 级", not bad and most <= 1 and len(res) == 50 and sum(r[2] > 0 for r in res) == 10, f"{len(res)} 局、{frames:,} 张；整张彩色 {colour:,} 张，最多差 {most} 级；彩色摘要不同的 {sum(r[4] for r in res)} 张 {bad[:3] or ''}"


def set_base(p):
    global BASE
    BASE = Path(p)


def replay_one(t):
    """真的模型，照存下的重放：环境给的换成乱码；再反过来证一次。"""
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import pair_run as yr
    from cerebel.evaluation import see_synth as ss
    if "kit" not in HELD:
        HELD["kit"], HELD["scene"] = batch.rig()[0], LiberoGoalScene(pd.TASK)
    kit, scene, rec = HELD["kit"], HELD["scene"], yt.load(BASE / yd.path(t))
    again = lambda **kw: ss.replay_differs(rec, yr.replay(kit, rec, t, scene.state_spec, scene.control_spec, **kw))
    return yd.path(t), t["arm"], again()[0], again(raw_rule=True)[1] if t["arm"] == yd.PAIR else 0


def replayed(arms=(yd.PAIR, yd.IDEAL)):
    with get_context("spawn").Pool(4, set_base, (str(BASE),)) as pool:
        return replay_items(pool.map(replay_one, [t for w in arms for t in fifty(w)], chunksize=1))


def replay_items(res):
    """→ 看图、完美的眼睛各一项。"""
    out = []
    for w, say in ((yd.PAIR, "3. 看图五格的 800～809，四样东西、标记点、开度全换成乱码（历史里的也换），照存下的报告重放中间层：每一步的命令、收到的、规则乙、报的事逐位相同；反证：故意让规则乙读换以前的，区域或者计数有变化"), (yd.IDEAL, "6. 完美的眼睛五格的 800～809，奶酪、酒瓶、标记点、开度全换成乱码，重放逐位相同：它没有读别的东西的真值")):
        mine = [r for r in res if r[1] == w]
        if not mine:
            continue
        bad, turned = [f"{p} {v}" for p, _, v, _ in mine if v], sum(n for *_, n in mine)
        out.append([say, not bad and len(mine) == 50 and (turned > 0 or w == yd.IDEAL), f"{len(mine)} 局 {bad[:3] or ''}" + (f"；反证 {turned:,} 步有变化，{sum(n > 0 for *_, n in mine)} 局" if w == yd.PAIR else "")])
    return out


def recount(X=None):
    """X：只核哪几局；不给就是全部。"""
    extra = []
    if X is not None:
        p = BASE / f"logs/only_{os.getpid()}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([[x["batch"], x["cell"], x["arm"], x["episode"]] for x in X]))
        extra = ["--only", str(p)]
    got = subprocess.run([sys.executable, str(ELSE), str(BASE), "--tables", str(TABLES), *extra], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    if extra:
        Path(extra[1]).unlink()
    return (None, f"另写的脚本出错：{(got.stderr.strip().splitlines() or [''])[-1][:200]}") if got.returncode else (json.loads(got.stdout), "")


def differ(R, other):
    """报表的数和另写的比：整数、真假、说法、精确分数完全一样；浮点数差不到 1e-6 → (不同的, 比了几个)。"""
    mine = {k: v for k, v in R.items() if k != "判"} | {"判": {k: v for k, v in R["判"].items() if k != "说"}}
    a, b = yt.st.leaves(tame(mine)), yt.st.leaves(tame(other))
    same = lambda x, y: abs(x - y) < 1e-6 if type(x) is float and type(y) is float else type(x) is type(y) and x == y
    return [k for k in sorted({*a, *b}) if k not in a or k not in b or not same(a[k], b[k])], len(b)


def settled(R, other):
    """→ (不许的, 比了几个, [放行的哪一个, 报表的数, 另写的数])。两边不同的只许是写死的那三个，而且逐步那边真的放行了；把那一局的盘子换成存下的再数一遍，要和报表一个都不差，才说明都是它带出来的。"""
    diff, n = differ(R, other["数"])
    if not diff or not other["放行"]:
        return diff, n, []
    left, _ = differ(R, other["用存下的"])
    a, b = (yt.st.leaves(tame(x)) for x in (R, other["数"]))
    return sorted({k for k in diff if k not in LET} | set(left)), n, [[k, a[k], b[k]] for k in diff if k in LET]


def golden_same():
    lack = [g for g in GOLDENS if not Path(g).exists()]
    if lack:
        return False, f"还没有录：{'、'.join(lack)}"
    good = 0
    for g in GOLDENS:
        p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), GOLDEN, g], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
        good += p.returncode == 0 and sum(x.startswith("相同") for x in p.stdout.splitlines()) == 10
    return good == len(GOLDENS), f"{'、'.join(Path(g).name for g in GOLDENS)} {good} 次各 10 组相同"


def let_line(other):
    """放行了哪一局，逐栏差多少；没有就不写。"""
    units = {"pos": "毫米", "move": "毫米", "turn": "毫米（离中心 100 毫米处）", "rounds": "轮"}
    return "".join(f"；放行了 {p}：" + "，".join(f"{k} {v['不同的张']} 张（头一张 {v['头一张']}，最多差 {v['最多差']:.4f} {units.get(k.split('_')[1], '成')}，第 {v['在第几张']} 张）" for k, v in told.items()) for p, told in other["放行"])


def common(X, commits, other, err, before, many):
    """两种收尾都要核的那几项。"""
    synth, listed = load_json(synth_at()), {x["path"] for x in X}
    ran = {x["batch"] for x in X}
    there = {str(p.relative_to(BASE)) for b in ran for p in (BASE / b / "steps").glob("*.npz")}
    after, _ = sealed()
    steps = f"{other['逐步']['局']:,} 局、{other['逐步']['步']:,} 步、{other['逐步']['张']:,} 张 {other['逐步']['不同'][:3] or ''}{let_line(other)}" if other else err
    shared, used = load_json(BASE / "logs/share.json"), {load_json(plan_of(b))["share"] for b in ran}
    commit = next(iter(commits))
    wrong = before_run(commit) + only_checks(commit)
    return [["4、6、8. 另写的脚本逐步重算：去掉手的点、模板、没见过的、三个起点、五种状态、重找的钟、到手步、参考点；歪、拿在手里怎么搬、完美的眼睛；规则乙、报在第几步、为什么停，P 的门、认、三本账、喂的、实发的命令；两个拿起来", other is not None and not other["逐步"]["不同"] and other["逐步"]["局"] == len(X), steps], alone(),
            ["7. 编码共用：先核再用，几批一样", used == {shared["use"]}, f"{'许用，用了' if shared['use'] else '不许用，各算各的'}；{'；'.join(f'{a} {c}' for a, _, c in shared['items'])}"],
            ["9、10. 合成检查：手算例，假批次，故意弄错的每一种都查得出", synth["passed"], f"{len(synth['items'])} 项全过，弄错 {synth['mutants']} 种"], places_item(yd.places()),
            ["没有多出来的文件；几批同一个提交；编码共用、示教第 0 帧那次提交到它，除了三张表逐字节相同；它到现在只改过核对那三个文件，跑的函数逐字没变；现在的代码和重做的合成检查相同", there == listed and len(commits) == 1 and not wrong, f"{len(there):,} 个文件；提交 {'、'.join(c[:7] for c in commits)}，现在 {batch.head()[:7]} {wrong or ''}"],
            ["设计原文没有变", yt.st.sha_of(yt.design()) == yt.SHA, f"{yt.BYTES:,} 字节"], ["旧记录照封存清单没有变，示教数据也没有变，用以前、用完以后各核一遍；看图模型的权重也没有变", not before and not after and not weights(), f"{many:,} 个文件"], ["golden 10 组不变", *golden_same()], ["输出不到 10 GB", room() < yd.FULL_DISK, f"{room() / 1e9:.2f} GB"]]


def finish(passed, items, bad, diff, files):
    print("\n".join(table(items)))
    if not passed:
        print("\n有问题的（前 12 条）：", *[f"- {a} {b} {c}" for a, b, c in bad[:12]], *([] if not diff else [f"- 数不同的 {len(diff)} 个：{diff[:12]}"]), "核对没有全过：停。没有写报表", sep="\n")
        return False
    batch.write_new(files)
    print(f"\n核对 {len(items)} 项全过。报表写在 {BASE}/report/")
    return True


def verify(n_jobs=14):
    """每一条都核完再一起看，有一条不过就停、不写报表。"""
    batch.need_clean()
    commits = {load_json(plan_of(b))["commit"] for b in yd.BATCHES}
    before, many = sealed()
    X, num = yt.registered(), yt.rules()
    bad, n, owed, rows, timed_, close = audit(X, n_jobs)
    items = items_of(bad, n, owed)
    with ThreadPoolExecutor(3) as pool:                             # 这几样都是另起进程的，一起跑
        other, drawn, played = (pool.submit(f) for f in (recount, redrawn, replayed))
        (other, err), drawn, played = other.result(), drawn.result(), played.result()
    whole = len(rows) == len(X)
    R, late = yt.report(rows, num) if whole else None, [sum(v) for v in zip(*(a for a, _ in timed_))]
    six = yt.gate_one(rows, late) if whole else []
    diff, compared, let = settled(R, other) if R and other else ([err or "没有跑齐"], 0, [])
    old = load_json(BASE / "gate_one.json") if (BASE / "gate_one.json").exists() else {"six": [], "passed": False}
    items += [[*drawn], *played, ["4. 另写的脚本重算报表里的每一个数和五条判据（区间的端点是精确分数）", not diff and compared > 0, f"{compared:,} 个 {diff[:3] or ''}{f'；放行 {len(let)} 个，把那一局的盘子换成存下的再数，一个都不差：{[k for k, *_ in let]}' if let else ''}"],
              ["关一：现在重算的和当时判的相同，另写的脚本算的也相同", bool(six) and yt.st.leaves(tame(six)) == yt.st.leaves(old["six"]) == yt.st.leaves(tame(other["关一"])) and old["passed"], "六样"], *common(X, commits, other, err, before, many)]
    passed = all(ok for _, ok, _ in items)
    told = clock_told(timed_) if timed_ else {}
    said = {} if not passed else {BASE / "report/report.json": dump({"R": R, "six": six, "items": items, "clock": told, "close": close, "commit": next(iter(commits)), "report commit": batch.head(), "predictions": yt.predictions(R, all(ok for _, ok, _ in six)), "let": {"数": let, "逐步": other["放行"]}, "queue": [q for b in yd.BATCHES for q in queue_of(b)], "share": load_json(BASE / "logs/share.json"), "places": yd.places()}),
                                  BASE / "report/rows.json": dump([slim(r) for r in rows]), BASE / "report/report.md": page(R, six, items, told, close, let)}
    return finish(passed, items, bad, diff, said)


def stopped(n_jobs=14):
    """关一没过停下的：已经跑了的各批核完，六样的数和分母写出来，没跑的写未评。"""
    batch.need_clean()
    gate_ = load_json(BASE / "gate_one.json")
    if gate_["passed"]:
        raise SystemExit("关一过了，用 verify")
    X = first_list()
    commits, (before, many) = {load_json(plan_of(b))["commit"] for b in FIRST}, sealed()
    bad, n, owed, rows, timed_, close = audit(X, n_jobs)
    items = items_of(bad, n, owed, [r for r in RULES if owed[f"{r[0]} 局"]])
    other, err = recount(X)
    six = yt.gate_one(rows, [sum(v) for v in zip(*(a for a, _ in timed_))])
    items += [*replayed((yd.IDEAL,)), ["4. 关一的六样，另写的脚本算的相同，和当时判的也相同", other is not None and yt.st.leaves(tame(six)) == yt.st.leaves(tame(other["关一"])) == yt.st.leaves(gate_["six"]), ""], *common(X, commits, other, err, before, many)]
    passed, told = all(ok for _, ok, _ in items), clock_told(timed_)
    lines = ["# 碗也靠看（Y）· 关一没过，停下", "", *six_lines(six), "", "五条判据：未评。看图的 500 局、没了和没有的 100 局：没有跑。", "", "## 计时", "", *clock_lines(told), "", "## 核对", "", *table(items)]
    return finish(passed, items, bad, [], {} if not passed else {BASE / "report/stopped.json": dump({"six": six, "items": items, "clock": told, "close": close}), BASE / "report/rows.json": dump([slim(r) for r in rows]), BASE / "report/report.md": "\n".join(lines) + "\n"})


LONG_ONES = ("errs", "fit", "unseen", "gone", "lean", "drift")


def slim(r):
    """逐局那份不写一张一张的。"""
    return {k: {a: b for a, b in v.items() if a not in LONG_ONES} if isinstance(v, dict) else v for k, v in r.items() if k not in ("carry", "free", "dish")}


# ======================================================================
# 报表的样子
# ======================================================================
f_ = lambda v, k=2: "—" if v is None else f"{float(v):.{k}f}"
yes = lambda b: "过" if b else "**没过**"
band = lambda c: f"{float(c['diff']):+.2f}（{float(c['lo']):+.2f}～{float(c['hi']):+.2f}）"
dist = lambda d, k=1: f"{f_(d.get('中位'), k)} / {f_(d.get('95%'), k)}"
most_ = lambda d, k=1: f"{dist(d, k)} / {f_(d.get('最大'), k)}"


def six_lines(six):
    show = lambda c: "，".join(f"{k} {band(v)}" for k, v in c.items()) if all(isinstance(v, dict) and "diff" in v for v in c.values()) else json.dumps(tame(c), ensure_ascii=False).replace('"', "")
    return ["## 关一", "", *hs.table(["第几样", "哪一样", "结果", "数和分母"], [[i, a, yes(ok), show(c)] for i, (a, ok, c) in enumerate(six, 1)])]


def clock_lines(told):
    return [*hs.table(["", "张", "中位", "95%", "最慢"], [[k, *([v, "", "", ""] if isinstance(v, str) else [v["个"], *(f_(v.get(a), 1) for a in ("中位", "95%", "最大"))])] for k, v in told.items() if k != "晚于钟"]), "", f"赶不上写死的到手步的 {told['晚于钟'][0]} / {told['晚于钟'][1]:,} 张。"]


def page(R, six, items, told, close, let):
    V, A, S, num, C, E = R["判"], R["各支"], R["五格合起来"], yt.rules(), R["五条"], R["看图五格"]
    ids = lambda v: "、".join(f"{yt.SAY[c]} {e}" for c, e in v) or "没有"
    P, G = S["看图"], R["半路没了"]
    share_ = 100 * P["说对"] / P["报了"] if P["报了"] else 0
    L = ["# 碗也靠看（Y）· 报表", "", "差都是百分点，同编号配对，按起点整簇重抽的 95% 区间；距离是毫米。", "", *six_lines(six), "", "## 五条判据", ""]
    L += hs.table(["判据", "线", "数", "结果"], [["一、放得成（看图 − 真值，五格）", f"下界 > {num.lines['一']:+.0f}", band(C["一"]), yes(V["一"])],
                                                  ["二、自己说得准，也说得出", f"报了的至少 95% 说对；至少 {num.many}/{num.of}；看图 − 真值下界 > {num.lines['二']:+.0f}", f"{P['说对']}/{P['报了']}（{share_:.1f}%），{yes(V['二 分'][0])}；{P['说对']}/{P['局']}，{yes(V['二 分'][1])}；{band(C['二'])}，{yes(V['二 分'][2])}", yes(V["二"])],
                                                  ["三、说看清了，就真看清了", "对上了的里，离真的（三维）超过 10 毫米的各不超过 0.1%；没有一局连着 5 张", "；".join(f"{t} {E[t]['超过 10 毫米']} / {E[t]['对上了']:,} 张（{100 * E[t]['超过 10 毫米'] / max(E[t]['对上了'], 1):.3f}%），{yes(v[0])}，最长连着 {E[t]['最长连着超过']} 张，{yes(v[1])}" for t, v in zip(yt.THING, V["三 分"])), yes(V["三"])],
                                                  ["四、碰倒别的（看图 − 真值，末帧）", f"上界 < {num.lines['四']:+.0f}", band(C["四"]), yes(V["四"])], ["五、没了就停", f"报“放好了”0 局；停对各至少 {num.stop}/40", "；".join(f"{t}没了 {G[t]['报放好了']} 局，{G[t]['停对']}/{G[t]['局']}，{yes(v)}" for t, v in zip(yt.THING, V["五 分"])), yes(V["五"])]])
    L += ["", f"照写死的：**{V['说']}**。", "", "## 三支合起来", "", *hs.table(["支", "放成", "报了“放好了”", "说对", "碰倒别的"], [[k, f"{d['放成']}/{d['局']}", d["报了"], d["说对"], d["碰倒别的"]] for k, d in S.items()]), "", "## 每格每支", ""]
    L += hs.table(["格 · 支", "放成", "报了“放好了”", "说对", "放成了没报", "误停", "没动", "没拿起来", "碰倒别的", "报在第几步（中位 / 95%）"], [[k, f"{d['放成']}/{d['局']}", d["报了"], d["说对"], d["放成了没报"], len(d["误停"]), len(d["没动"]), len(d["没拿起来"]), d["碰倒别的"], dist(d["报在第几步"], 0)] for k, d in A.items()])
    L += ["", "没说对的，一局只归一类：", "", *hs.table(["格 · 支", *yt.WHY], [[k, *(d["没说对"][w] for w in yt.WHY)] for k, d in A.items()])]
    L += ["", "误停的逐局：" + ("；".join(f"{k} " + "、".join(f"{e}（{w}，第 {n} 步）" for e, w, n in d["误停"]) for k, d in A.items() if d["误停"]) or "没有") + "。没拿起来的：" + ("；".join(f"{k} {'、'.join(map(str, d['没拿起来']))}" for k, d in A.items() if d["没拿起来"]) or "没有") + "。没动的：" + ("；".join(f"{k} {'、'.join(map(str, d['没动']))}" for k, d in A.items() if d["没动"]) or "没有") + "。"]
    L += ["", "## 报错的，逐局", "", *(hs.table(["格", "支", "编号", "第几步报", "碗离真盘子", "哪一类"], [[yt.SAY[c], yt.SAY[w], e, at, f_(off, 1), why] for c, w, e, at, off, why in R["报错的"]]) if R["报错的"] else ["没有。"])]
    L += ["", "## 各对的差（只描述，没有校正）", "", *hs.table(["", "差（95% 区间）", "多几局", "少几局", "McNemar"], [[k, band(c), c["多"], c["少"], f_(c["McNemar"], 3)] for k, c in {**{f"第{k}条": v for k, v in C.items()}, **R["别的差"]}.items()])]
    L += ["", "丢几个救几个：", "", *(f"- {k}：救回 {len(v['救'])} 局（{ids(v['救'])}），丢了 {len(v['丢'])} 局（{ids(v['丢'])}）。" for k, v in R["丢和救"].items())]
    things = [(f"{k} {t}", d[t]) for k, d in {**{k: d for k, d in A.items() if "碗" in d}, "看图五格": E}.items() for t in yt.THING]
    L += ["", "## 看得准不准（看图，从第 1 张到停下那一步；只描述）", "", *hs.table(["格 · 支 · 哪一样", "张", "对上了", "离真的（三维；中位 / 99% / 最大）", "超过 10 毫米", "歪差几度（中位 / 95% / 最大）", "对得上几成（中位 / 最小）", "没见过的占几成（中位 / 95% / 最大）", "去掉手的点（中位 / 95% / 最大）"], [[k, f"{s['张']:,}", f"{s['对上了']:,}（{100 * s['对上了'] / max(s['张'], 1):.2f}%）", f"{f_(s['差'].get('中位'))} / {f_(s['差'].get('99%'))} / {f_(s['差'].get('最大'))}", s["超过 10 毫米"], most_(s["歪差几度"]), f"{f_(s['对得上几成'].get('中位'), 3)} / {f_(s['对得上几成'].get('最小'), 3)}", most_(s["没见过的占几成"], 2), most_(s["去掉手的点"], 0)] for k, s in things])]
    L += ["", *hs.table(["格 · 支 · 哪一样", *yt.KIND, *(f"没对上的 · {a}" for a in yt.STAGE), "最长连着几张没对上", "起点：上一次的 / 跟着手动 / 从头", "重找 / 找到"], [[k, *(f"{v:,}" for v in s["状态"].values()), *s["没对上的在哪个阶段"].values(), s["最长连着没对上"], " / ".join(f"{v:,}" for v in s["用了哪个起点"].values()), " / ".join(map(str, s["按名字重找"]))] for k, s in things])]
    L += ["", "绕竖轴真的转了几度、量出来的飘了几度：", "", *hs.table(["格 · 支 · 哪一样", "停下时真的转了（最小 / 中位 / 最大）", "量出来的和真的差（中位 / 95% / 最大）"], [[k, f"{f_(s['绕竖轴真的转了'].get('最小'), 1)} / {f_(s['绕竖轴真的转了'].get('中位'), 1)} / {f_(s['绕竖轴真的转了'].get('最大'), 1)}", most_(s["绕竖轴量出来的飘了"])] for k, s in things])]
    by = {k: d for k, d in A.items() if "手上的碗" in d}
    L += ["", "## 中间层手上的，离那一刻真的（三维；中位 / 95% / 最大；只描述）", "", *hs.table(["格 · 支", "碗，拿在手里", "碗，不在手里", "盘子", "从拿起来以前那一张搬的步", "中间层比真的晚几步认（中位 / 95%）"], [[k, most_(d["手上的碗"]["拿在手里"]), most_(d["手上的碗"]["不在手里"]), most_(d["手上的盘子"]), d["从拿起来以前的那一张搬的步"], dist(d["中间层比真的晚几步认"], 0)] for k, d in by.items()])]
    L += ["", "## 去抓的门、补了多少、抓的地方（中位 / 95% / 最大；只描述）", "", *hs.table(["格 · 支", "去抓的门关在第几步", "拿起来时一共多走了", "抓的地方和真值那支差", "比真值那支晚几步拿起来（中位 / 95%）", "谓词头一次成立（中位 / 95%）", "碗最后离真盘子（中位 / 95%）"], [[k, most_(d["去抓的门关在第几步"], 0), most_(d["拿起来时一共多走了"]), most_(d["抓的地方和真值那支差"]) if "抓的地方和真值那支差" in d else "—", dist(d["比真值那支晚几步拿起来"], 0) if "比真值那支晚几步拿起来" in d else "—", dist(d["谓词头一次成立"], 0), dist(d["碗最后离真盘子"])] for k, d in A.items()])]
    yn = lambda b: "—" if b is None else "是" if b else "否"
    for t in yt.THING:
        g = G[t]
        L += ["", f"## {t}半路没了，逐局", "", f"停对 {g['停对']}/{g['局']}，报“放好了” {g['报放好了']} 局，没拿起来 {g['没拿起来']} 局。", "", *hs.table(["编号", "真的第几步拿起来", "报的是什么", "第几步", "没有合过爪" if t == "碗" else "拿起来以后没有张过爪", "停满时两指都碰着碗", "停对"], [[e, "—" if c is None else c, k, n, yn(a), yn(b), yn(ok)] for e, c, k, n, a, b, ok in g["逐局"]])]
    L += ["", "## 一开始就没有，逐局", "", *hs.table(["没有哪一样", "编号", "报的是什么", "走了几步"], [[t, *v] for t, rows in R["一开始就没有"].items() for v in rows])]
    c = yd.places()
    L += ["", "## 参考点（示教第 0 帧 48 条，毫米）", "", *hs.table(["", "c", "48 条之间散多少", "小克离线量的"], [[t, *("、".join(f"{x:.2f}" for x in v) for v in (c["c"][i], c["散"][i], MINE_C[i]))] for i, t in enumerate(yt.THING)])]
    L += ["", "## 原位时正挨着的", "", *(hs.table(["哪一格", "编号", "哪一样", "挨着什么", "变了几毫米"], [[yt.SAY[a], b, d, e, g] for a, b, d, e, g in close]) if close else ["没有。"])]
    sh = load_json(BASE / "logs/share.json")
    L += ["", "## 计时、显存", "", *clock_lines(told), "", f"看图一局最多用多少显存（一个眼睛的进程，MB）：{most_(E['显存最多'], 0)}（中位 / 95% / 最大）。编码共用那一条：{'许用，用了' if sh['use'] else '不许用，各算各的'}；一张几毫秒 {json.dumps(sh['一张几毫秒'], ensure_ascii=False)}，显存 {json.dumps(sh['MB'], ensure_ascii=False)}。"]
    Q = yt.predictions(R, all(ok for _, ok, _ in six))
    L += ["", "## 预测", "", f"成立 {sum(p[4] for p in Q)}/{len(Q)}：Claude {sum(p[4] for p in Q if p[0] == 'Claude')}/7，Astra {sum(p[4] for p in Q if p[0] == 'Astra')}/7。", "", *hs.table(["谁", "第几条", "说的", "实际", "成立"], [[a, b, c, d, "是" if e else "否"] for a, b, c, d, e in Q])]
    L += ["", "## 跑完以后放行的那一处，报表里两边的数", "", *(hs.table(["哪一个数", "报表（存下的）", "另写的"], [[k, f"{a:.7f}", f"{b:.7f}"] for k, a, b in let]) if let else ["没有用到。"])]
    return "\n".join([*L, "", "## 核对", "", *table(items)]) + "\n"


# ======================================================================
# 图：照登记写死的挑
# ======================================================================
def chosen(rows):
    """五格看图的 800：真的拿起来那一步、报的那一步。→ [(行, 第几步，没有是 None, 说的是什么)]。"""
    at = {(r["batch"], r["cell"], r["arm"], r["episode"]): r for r in rows}
    out = []
    for c in yt.CELLS:
        r = at["main", c, yt.PAIR, 800]
        out += [(r, r["lift"], "真的拿起来那一步"), (r, r["steps"] if r["event"] != yt.SILENT and r["steps"] else None, f"报“{r['event']}”那一步")]
    return out


def figs(n_jobs=14):
    from PIL import Image, ImageDraw, ImageFont

    from cerebel.perception.place import Lens, shrink
    out = BASE / "report/figs"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    rows = load_json(BASE / "report/rows.json")
    out.mkdir(parents=True)
    font = next((ImageFont.truetype(p, 18) for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc") if Path(p).exists()), None) or ImageFont.load_default()
    edge, told, color = lambda m: m & ~shrink(m), [], ((255, 0, 255), (0, 200, 255))
    for i, (r, n, why) in enumerate(chosen(rows), 1):
        who = f"{yt.SAY[r['cell']]} {r['episode']}"
        if n is None:
            told.append([None, f"{who} {why}：没有"])
            continue
        name = f"{r['cell']}_pair_ep{r['episode']:03d}.npz"
        rec, im = yt.load(BASE / "main/steps" / name), np.array(np.load(BASE / "main/full" / name)["rgb"][n])
        k, lens, size = int(rec["hand_k"][n]), Lens(rec["cam_pos"], rec["cam_mat"], float(rec["cam_fovy"]), pd.SIZE), pd.SIZE
        for w, c in zip(yt.WHAT, color):
            im[edge(np.unpackbits(rec[f"{w}_ring"][k]).reshape(size, size).astype(bool))] = c
        big = Image.fromarray(im).resize((1024, 1024), Image.NEAREST)
        draw, said = ImageDraw.Draw(big), []
        for j, (w, t, c) in enumerate(zip(yt.WHAT, yt.THING, ("yellow", "white"))):
            p = rec[f"{w}_pos"][k]
            d = (p - lens.pos) @ lens.mat
            x, y = 2 * (size / 2 - lens.focal * d[0] / d[2]), 2 * (size / 2 + lens.focal * d[1] / d[2])
            draw.line((x - 12, y, x + 12, y), fill=c, width=3)
            draw.line((x, y - 12, x, y + 12), fill=c, width=3)
            of = int(rec["hand_of"][n][j])
            said.append(f"{t}：{yt.KIND[rec['hand_kind'][n][j]]}，位置是第 {of} 张的，离那一张真的 {1000 * np.linalg.norm(p - rec[f'{w}_real'][of]):.1f} 毫米，离这一刻真的 {1000 * np.linalg.norm(p - rec['state_obj_pos'][n, (0, 3)[j]]):.1f}")
        sheet = Image.new("RGB", (1024, 1140), "white")
        sheet.paste(big, (0, 116))
        head = f"{who} 第 {n} 步（{why}）；画面是走完第 {n} 步的，圈和原点是这一步手上最新的第 {k} 张的"
        ImageDraw.Draw(sheet).text((8, 4), "\n".join([head, *said, "紫 = 碗的圈，青 = 盘子的圈；黄十字 = 报的碗的原点，白十字 = 报的盘子的原点（没有补过的）"]), fill="black", font=font)
        file = f"{i:02d}_{r['cell']}_ep{r['episode']}_n{n:03d}.png"
        sheet.save(out / file)
        told.append([file, f"{head}。" + "；".join(said)])
    (out / "list.json").write_text(dump(told))
    print(*[f"{a or '（没有图）'}：{b}" for a, b in told], sep="\n")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=yd.OUT)
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("what", choices=["share", "ref", "tables", "synth", "run", "gate", "verify", "stopped", "figs", "worker"])
    p.add_argument("rest", nargs="*")
    a = p.parse_args()
    BASE = Path(a.out)
    if a.what == "synth":
        from cerebel.evaluation import pair_synth
        ok = pair_synth.main(BASE / SYNTHS[(BASE / SYNTHS[0] / "report.json").exists()], sys.modules["__main__"])
    elif a.what == "worker":
        worker(a.rest[0], int(a.rest[1]), int(a.rest[2]))
        ok = True
    elif a.what == "run":
        ok = run(a.rest[0], a.jobs)
    elif a.what == "gate":
        ok = {"old": gate_old, "one": gate_one}[a.rest[0]](a.jobs or 14)
    elif a.what in ("share", "ref", "tables"):
        ok = {"share": share, "ref": ref, "tables": tables_}[a.what]()
    else:
        ok = {"verify": verify, "stopped": stopped, "figs": figs}[a.what](a.jobs or 14)
    sys.exit(0 if ok else 1)
