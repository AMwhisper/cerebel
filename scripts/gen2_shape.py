"""认整个形状（X）的运行入口。设计、判据、登记见 docs/gen2/shape.md，跑批用的数在 evaluation/shape_design.py；核对那边的清单、门槛从设计原文和登记里读（shape_stats.py）。

    python scripts/gen2_shape.py synth         # 合成检查：手算例，故意弄错，假批次从头走完报表再弄坏
    python scripts/gen2_shape.py memory        # 少占显存那一条：重画 W 的 260、261，原来的写法看两遍、放掉旧图的看一遍，定用不用 → logs/memory.json；没有这个文件不许开跑
    python scripts/gen2_shape.py run old       # 照这个次序：old、time；moved（开局就挪的真值，滑的向量从它读）、truth、check；shape、see、gone、none
    python scripts/gen2_shape.py gate old      # old、time 跑完：核老编号、钟，估正式要多久、显存硬盘要多少
    python scripts/gen2_shape.py gate fed      # 真值、check 跑完：核喂真值
    python scripts/gen2_shape.py verify        # 从头核，出六条判据和全部报表 → report/
    python scripts/gen2_shape.py figs          # 照登记写死的挑图 → report/figs/
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_shape/<哪一次>，每次提交以后各录一次；verify 会核）

输出在 runs/gen2_shape/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录只读，用以前、用完以后各照封存清单核一遍。中断了用同一条命令续跑：先把已有的逐个读一遍，坏的挪开留着。核对全过以前不露判据的数，也不露放成、说对了几局。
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
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import shape_design as xd
from cerebel.evaluation import shape_stats as xt
from cerebel.evaluation.batch import load_json
from cerebel.perception.look import FILES, WEIGHTS

BASE = Path(xd.OUT)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", ["runs/refactor_golden/gen2_see/closing", "runs/refactor_golden/gen2_shape/registered", "runs/refactor_golden/gen2_shape/code"]
ELSE = Path(__file__).with_name("gen2_shape_recount.py")
DESKTOP = ("gnome-remote-desktop", "gnome-shell", "Xorg", "Xwayland")      # 系统自己的桌面程序；计时的时候别的一个都不许有
SLOWER = 9.21 / 5.03                                                # W 三格看图每局平均的秒数 ÷ 单进程计时每局平均的，登记补的读法第 7 条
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
    """旧记录照两份封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
    bad, many = [], 0
    with Pool(8) as pool:
        for path, (n, own) in xd.SEALS.items():
            want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
            wrong, many = sum(a != b for a, b in zip(pool.map(digest_of, want, chunksize=64), want.values())), many + len(want)
            bad += [f"{path}：{x}" for x, no in (("清单自己变了", own != digest_of(path)), (f"有 {len(want)} 个，应为 {n}", len(want) != n), (f"变了或者没有的 {wrong} 个", wrong)) if no]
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


# ======================================================================
# 少占显存
# ======================================================================
def alike(got):
    """三遍 → (许不许用, 逐项)。许用：三遍的圈、分数逐位相同，头一局每一遍都在第 0 张以后真的找到过。"""
    one, rest, items = got["原来的一"], {k: v for k, v in got.items() if k != "原来的一"}, []
    for name, two in rest.items():
        same = all(np.array_equal(a["rings"], b["rings"]) and np.array_equal(a["scores"], b["scores"], equal_nan=True) for a, b in zip(one, two)) and len(one) == len(two)
        items.append([f"{name}和原来的头一遍，圈、分数逐位相同", bool(same), f"{sum(len(a['rings']) for a in two)} 张"])
    items.append(["头一局每一遍都重找过、找到过", all(any(n > 0 for n in v[0]["found"]) for v in got.values()), "；".join(f"{k} 第 {'、'.join(map(str, v[0]['found']))} 张" for k, v in got.items())])
    return all(ok for _, ok, _ in items), items


def memory():
    from cerebel.evaluation import plate as pl
    from cerebel.evaluation import shape_run as xr
    batch.need_clean()
    bad = before_run(memory=False)
    old, _ = sealed()
    if bad or old or (BASE / "logs/memory.json").exists():
        raise SystemExit("；".join(bad + old) or "已经定过了，不覆盖")
    (BASE / "logs").mkdir(parents=True, exist_ok=True)
    frames, told = [], []
    stage = pl.Stage()
    for k in xd.MEMORY:
        src, keep = f"{xd.W}/main/steps/{k}.npz", BASE / f"memory/{k}.npz"
        if not keep.exists():
            stage.open({"cell": "here", "source": src})
            shots = [stage.shoot(n) for n in range(int(xt.load(src)["meta"]["event"]["step"]) + 1)]
            pos, mat, fovy = stage.cam.pose()
            batch.save_once(keep, {"rgb": np.array([s["rgb"] for s in shots]), "depth": np.array([s["depth"] for s in shots]), "pos": pos, "mat": mat, "fovy": np.array(fovy)}, 0)
        with np.load(keep) as z:                                    # 三遍都读存下的这一份
            f = {"rgb": z["rgb"], "depth": z["depth"], "pose": (z["pos"], z["mat"], float(z["fovy"]))}
        rec = xt.load(src)
        frames.append(f)
        told.append({"局": k, "张": len(f["rgb"]), "深度和 W 存的摘要不同的": sum(pl.digest(d) != s for d, s in zip(f["depth"], rec["eye_depth_sha"])), "彩色不同的": sum(pl.digest(d) != s for d, s in zip(f["rgb"], rec["eye_rgb_sha"]))})
    stage.close()
    got = xr.three_times(frames, sys.stdout)
    use, items = alike(got)
    batch.save_once(BASE / "memory/passes.npz", {f"{i}_{j}_{k}": v[k] for i, p in enumerate(got.values()) for j, v in enumerate(p) for k in ("rings", "scores", "box")}, 0)
    said = {"use": use, "commit": batch.head(), "items": items, "frames": told, "MB": {name: [{"开头": round(v["before"] / 2 ** 20, 1), "最多": round(v["memory"] / 2 ** 20, 1)} for v in p] for name, p in got.items()}}
    batch.write_new({BASE / "logs/memory.json": dump(said)})
    print("\n".join(table(items)), f"\n{'许用' if use else '不许用，照旧'}；{json.dumps(said['MB'], ensure_ascii=False)}；{told}", sep="\n")
    return True


def decided():
    p = BASE / "logs/memory.json"
    if not p.exists():
        raise SystemExit("少占显存用不用还没有定（logs/memory.json）：不许开跑")
    return bool(load_json(p)["use"])


# ======================================================================
# 跑
# ======================================================================
plan_of = lambda b: BASE / b / "plan.json"
NEED = {"old": (), "time": ("part old",), "moved": ("gate old",), "truth": ("part moved",), "check": ("part truth",), "shape": ("gate fed",), "see": ("gate fed",), "gone": ("gate fed",), "none": ("gate fed",)}      # 开跑以前要先有的


def room():
    return sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file())


def lacking(name):
    b, jobs = xd.part(name)
    return batch.missing(BASE / b, jobs)


def sound(jobs, out):
    """接着跑以前，已有的逐个读一遍；读不出来的挪开留着 → 挪开的。"""
    broken = []
    for t in jobs:
        p = out / t["file"]
        if p.exists():
            try:
                xt.load(p)
            except Exception:
                q = p.with_name(p.name + f".broken{int(time.time())}")
                p.rename(q)
                broken.append(str(q))
    return broken


def card(what="compute-apps=pid,process_name,used_memory", kind="query-"):
    return [x.strip() for x in subprocess.run(["nvidia-smi", f"--{kind}{what}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()]


strangers = lambda said: [x for x in said if not any(d in x for d in DESKTOP)]


def before_run(commit=None, memory=True):
    """每次开跑以前：合成检查过了、代码没变，几批同一个提交，少占显存那一条定了 → 问题。"""
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        return ["合成检查还没有过"]
    bad = [] if batch.same_code(load_json(p)["commit"]) else ["合成检查之后改过代码：先重做"]
    bad += [f"几批要在同一个提交上跑：现在的提交和 {b} 的不同" for b in xd.BATCHES if plan_of(b).exists() and load_json(plan_of(b))["commit"] != (commit or batch.head())]
    if memory:
        decided()
        bad += [] if batch.same_code(load_json(BASE / "logs/memory.json")["commit"]) else ["少占显存那一条定了以后改过代码：先重做"]
    return bad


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
        bad = old + weights() + (["输出超过 15 GB：停"] if room() > xd.FULL_DISK else [])
        print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not old else old}", flush=True)
    if bad:
        raise SystemExit("；".join(bad))
    b, jobs = xd.part(name)
    out = BASE / b
    from cerebel.evaluation import handoff_design as hd
    plan = {"batch": b, "commit": batch.head(), "design_sha256": xd.DESIGN_SHA256, "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "ema": hd.CKPT_EMA, "weights": {k: WEIGHTS[k][1] for k in ("gdino", "sam")}, "free": decided(), "tasks": xd.tasks(b)}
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
    g = xd.group(jobs[0])
    return launch(name, b, g, len(todo), 1 if name == "time" else min(n_jobs or xd.JOBS[g], xd.JOBS[g], len(todo)), plan["commit"], broken)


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
    print(f"{name}：{time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 局；显存最多 {most[0]} MB；输出一共 {room() / 1e9:.2f} GB", flush=True)
    return not left and not any(codes) and room() <= xd.FULL_DISK


def worker(name, i, n):
    from cerebel.evaluation import shape_run as xr
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    b, jobs = xd.part(name)
    out, g = BASE / b, xd.group(jobs[0])
    todo = [t for t in jobs[i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    rig = xr.Rig()
    with open(out / f"eye_{name}{i}.log", "a") as log:
        if g != "blind":
            rig.eye(g, log, decided())
        for t in todo:
            if room() > xd.FULL_DISK:
                raise SystemExit("输出超过 15 GB：停")
            t0 = time.time()
            arrays, told, rgb = xr.run(rig, kit, specs, xd.located(t, BASE))
            who = {**{k: v for k, v in told.items() if k not in t}, **info, **t, "ema_after": weights_digest(kit.policy.state_dict()), "pid": os.getpid(), "seconds": round(time.time() - t0, 2)}
            if rgb is not None and not (out / "full" / Path(t["file"]).name).exists():
                batch.save_once(out / "full" / Path(t["file"]).name, {"rgb": rgb}, i)
            batch.save_once(out / t["file"], {**arrays, "meta": np.array(json.dumps(who, ensure_ascii=False))}, i)
            print(t["file"], flush=True)                            # 核对之前不看成败
        rig.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
RULES = (("齐全", "齐全：照登记的清单，每个文件都在；编号、种子、起点、提交、模型，镜像的设施，长度，旧图放没放掉和定下来的一样"), ("摆法", "开局就挪的，方向是登记那张表里同编号的，照次序试；别的不挪"),
         ("滑", "2. 拿起才滑，几支登记的都是同编号开局就挪·真值登记的那个向量，没拿起来的也核；真的滑了哪几步，照各支自己的拿起、张爪、走了几步另推，逐步相同；每一段是向量的十分之一，别的没动"),
         ("老编号", "1. 老编号的真值，和 W 的真值那支整局（含停住的 20 步）逐位相同：整份状态、实发的命令、策略给的命令、采样的步、随机数、报的事"), ("喂真值", "喂真值：镜像、新的眼睛都开着、喂真值的，和真值那支整局逐位相同"),
         ("收到的", "真值没漏：中间层每一步收到的七项 = 真的状态，盘子那一行逐位等于从报告换算的（看真值的原样）"), ("送过什么", "真值没漏：送给眼睛的只有图、深度、标定、名字；它的进程里没有不该有的模块；开的是该开的那一种"),
         ("新的眼睛", "3. 新看图真的在用眼睛：每一步盘子那一行都换过，没有脚印，没有“相容”，状态写的是新的五种"), ("旧的眼睛", "3. 旧看图走的是 W 自己的类和眼睛：存的样子、状态的名字都是 W 的"),
         ("接触", "裁判直接读的接触，和子步记录器最后一个小拍的逐步相同"), ("谓词", "裁判读的谓词，和逐步记录、几何对得上：成立的时候碗离真盘子不到 3 厘米、不比它低"), ("藏", "半路没了的：拿起来的下一步一次挪走，别的没动；以后不动，画面里一个像素都没有"), ("没动", "一开始就没有的：一步都没有动，报的是没看到盘子"))
old_path = lambda p: p
QUAT = np.array(sd.Q)
walked = lambda x: x["batch"] != "none"


def offset_of(x):
    """这个编号登记的滑的向量；那一局没有就是 None。"""
    v = xd.located({"vector": xt.vector_of(x)}, BASE)["vector"]
    p = Path(old_path(v))
    if not p.exists():
        return None
    with np.load(p) as z:
        return json.loads(str(z["meta"]))["placed"]["offset"]


def check_one(plans, x):
    """一局：照清单核到底，再数成一行。遇到不过的接着核。"""
    num, n, owed, bad, name = xt.rules(), Counter(), Counter(), [], x["path"]
    p, b, w = BASE / name, x["batch"], x["arm"]
    owed.update({"齐全 局": 1, "摆法 局": walked(x), "滑 局": x["cell"] == "slide", "老编号 局": x["old"] is not None, "喂真值 局": w == xt.FED, "收到的 局": walked(x), "送过什么 局": w != xt.TRUTH, "新的眼睛 局": w == xt.SHAPE, "旧的眼睛 局": w == xt.SEE, "接触 局": walked(x), "谓词 局": walked(x), "藏 局": b == "gone", "没动 局": b == "none"})
    if not p.exists():
        return {"n": n, "owed": owed, "bad": [("齐全", name, "没有")], "row": None}
    rec = xt.load(p)

    def did(rule, got, steps=None, unit="步"):
        bad.extend((rule, name, v) for v in got)
        n[f"{rule} 局"] += 1
        if steps is not None:
            n[f"{rule} {unit}"] += steps
    did("齐全", xt.sourced(rec, x, plans[b]))
    if walked(x):
        did("摆法", xt.placed_right(rec, x))
    if x["cell"] == "slide":
        v = offset_of(x)
        got, pieces = xt.slid_right(rec, x, v) if v else (["开局就挪·真值那一局没有"], 0)
        did("滑", got, pieces, "段")
    if x["old"]:
        did("老编号", xt.as_same(rec, xt.load(old_path(x["old"]))), len(rec["flat"]) - 1)
    if w == xt.FED:
        twin = BASE / f"main/steps/{x['cell']}_truth_ep{x['episode']:03d}.npz"
        did("喂真值", xt.st.as_twin(rec, xt.load(twin)) if twin.exists() else ["真值那一局没有"], len(rec["flat"]) - 1)
    if w != xt.TRUTH:
        did("送过什么", xt.told_right(rec, x), len(rec["eye_n"]), "张")
    if w == xt.SHAPE:
        got, many = xt.by_eye(rec, x)
        did("新的眼睛", got, many)
    if w == xt.SEE:
        did("旧的眼睛", xt.old_eye(rec, x), len(rec["eye_n"]), "张")
    if "given" in rec:
        wrong, many = xt.received(rec, x, num.w, QUAT)
        did("收到的", [f"第 {k} 步" for k in wrong[:3]], many)
        wrong, many = xt.st.touched(rec)
        did("接触", [f"第 {k + 1} 步" for k in wrong[:3]], many)
        won, O = rec["judge"][:, 0], rec["state_obj_pos"][1:]
        own = rec["own"][rec["held"] == 0] == 1
        far = np.hypot(*(O[:, 0] - O[:, 3])[:, :2].T)
        did("谓词", (["和逐步记录不同"] if not np.array_equal(won[:len(own)], own) else []) + (["成立的时候碗不在盘子上"] if (won & ((far > 0.031) | (O[:, 0, 2] < O[:, 3, 2] - 0.001))).any() else []), len(won))
    if b == "gone":
        did("藏", xt.st.hidden(rec, x, num))
    if b == "none":
        did("没动", [] if rec["meta"]["event"] == {"kind": xt.UNSEEN, "step": 0} and len(rec["flat"]) == 1 and "action_cmd" not in rec and rec["eye_why"][0] != 0 else ["动了，或者报的不对"])
    late = xt.behind(rec, num) if b == "time" else None
    return {"n": n, "owed": owed, "bad": bad, "row": xt.brief(rec, x, num), "late": late, "sec": (rec["eye_sec"], rec["eye_looked"]) if b == "time" else None, "offset": rec["meta"].get("offset")}


def audit(X, n_jobs):
    """→ (问题, 核了多少, 应核多少, 各行, 计时那几局的, {(支, 编号): 登记的向量})。"""
    plans = {b: load_json(plan_of(b)) for b in {x["batch"] for x in X}}
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_one, plans), X, chunksize=2)
    add = lambda k: sum((r[k] for r in res), Counter())
    return [b for r in res for b in r["bad"]], add("n"), add("owed"), [r["row"] for r in res if r["row"]], [(r["late"], r["sec"]) for r in res if r.get("late")], {(x["arm"], x["episode"]): r.get("offset") for x, r in zip(X, res) if x["batch"] == "main" and x["cell"] == "slide"}


def items_of(bad, n, owed, rules=RULES):
    """每一条：有没有问题，核够没有，核到的是 0 就算没过。"""
    out = []
    for rule, say in rules:
        mine, k = [b for b in bad if b[0] == rule], f"{rule} 局"
        counted = "、".join(f"{v:,} {c.split()[1]}" for c, v in n.items() if c.split()[0] == rule)
        out.append([say, not mine and n[k] == owed[k] > 0 and all(v > 0 for c, v in n.items() if c.split()[0] == rule), f"{counted or '一局都没核到'}{'' if n[k] == owed[k] else f'，应核 {owed[k]:,} 局'} {[f'{p} {v}' for _, p, v in mine[:3]] or ''}"])
    return out


def clock_item(timed):
    """计时 → (项, 另报的各样)。"""
    late, many = (sum(v) for v in zip(*(a for a, _ in timed)))
    sec, looked = (np.concatenate([s[i][1:] for _, s in timed]) for i in range(2))
    ms = 1000 * sec
    told = {"第 0 张（连做模板）": xt.spreads(1000 * np.array([s[0][0] for _, s in timed])), "平常的": xt.spreads(ms[~looked]), "按名字重找的": xt.spreads(ms[looked]) if looked.any() else "没有考到", "晚于钟": [late, many]}
    return ["8. 钟没有写快：计时的 10 局，当场量的（连对形状）从 0 排队，赶不上写死的到手步的不超过 1%", many > 0 and Fraction(late, many) <= xt.rules().behind and len(timed) == 10, f"{late} / {many:,} 张；平常的中位 {told['平常的'].get('中位', float('nan')):.1f} 毫秒，最慢 {ms.max():.1f}；按名字重找的 {int(looked.sum())} 张"], told


queue_of = lambda b: [json.loads(v) for v in (BASE / b / "queue.jsonl").read_text().splitlines()]


def gate_old(n_jobs=14):
    """正式开跑以前：老编号、钟，再估正式要多久。不看放成、说对。"""
    X = [x for x in xt.registered() if x["batch"] in ("old", "time")]
    bad, n, owed, _, timed, _ = audit(X, n_jobs)
    clock, told = clock_item(timed)
    lone = [json.loads(str(np.load(BASE / x["path"])["meta"]))["seconds"] for x in X if x["batch"] == "time"]
    pace = {"eye": float(np.mean(lone)) * SLOWER, "blind": sum(q["wall"] * q["jobs"] for q in queue_of("old")) / 30}
    many = {"eye": 880, "blind": 600}
    hours = (pace["eye"] * many["eye"] / 3 + pace["blind"] * many["blind"] / 14) / 3600
    size = {g: float(np.mean([(BASE / x["path"]).stat().st_size for x in X if x["batch"] == b])) for g, b in (("eye", "time"), ("blind", "old"))}
    disk = sum(size[g] * many[g] for g in many) / 1e9 + 1.0
    most = max(q["card most"] for b in ("old", "time") for q in queue_of(b))
    fits = ["估正式的：不到 3 小时，不到 15 GB", hours < xd.HOURS and disk < 15, f"约 {60 * hours:.0f} 分钟（看图的一局 {pace['eye']:.1f} 进程秒，看真值的 {pace['blind']:.1f}），约 {disk:.2f} GB；到现在显存最多见过 {most} MB"]
    return gate("old", [*items_of(bad, n, owed, [r for r in RULES if r[0] in ("齐全", "摆法", "滑", "老编号", "收到的", "送过什么", "新的眼睛", "接触", "谓词")]), clock, alone(), fits], {"clock": told, "hours": hours, "disk": disk, "pace": pace})


def alone():
    lone = queue_of("time")
    return ["计时那一批单进程，开跑时显卡上除了系统的桌面程序，没有别的计算程序", all(q["jobs"] == 1 and not strangers(q["card before"]) for q in lone), f"{len(lone)} 次跑完；开跑时有 {[x.split(', ', 1)[1] for q in lone for x in q['card before']] or '没有'}"]


def gate_fed(n_jobs=14):
    """喂真值的 30 局对真值；真值 600 局的摆法、滑也先核。"""
    X = [x for x in xt.registered() if x["arm"] == xt.FED or x["batch"] == "main" and x["arm"] == xt.TRUTH]
    bad, n, owed, *_ = audit(X, n_jobs)
    return gate("fed", items_of(bad, n, owed, [r for r in RULES if r[0] in ("齐全", "摆法", "滑", "喂真值", "收到的", "送过什么", "接触", "谓词")]), {})


def gate(name, items, more):
    passed = all(ok for _, ok, _ in items)
    print("\n".join(table(items)), f"\n这一关{'全过' if passed else '没有全过：停'}", sep="\n")
    if passed:
        (BASE / f"gate_{name}.json").write_text(dump({"passed": True, "items": items, **more}))
    return passed


def thirty():
    """重画、乱码的 30 局：三格新看图的 400～409。"""
    return [t for t in xd.tasks(xd.MAIN) if t["arm"] == xd.SHAPE and t["episode"] in xd.FIRST]


HELD = {}


def redraw_one(t):
    from cerebel.evaluation import plate as pl
    stage = HELD["stage"] = HELD.get("stage") or pl.Stage()
    path = str(BASE / xd.path(t))
    rec, whole = xt.load(path), BASE / "main/full" / Path(path).name
    stage.open({"cell": "here", "source": path})
    rgb = np.load(whole)["rgb"] if whole.exists() else None
    bad, most, apart = [], 0, 0
    for n in range(len(rec["eye_n"])):
        s = stage.shoot(n)
        bad += [f"{t['file']} 第 {n} 张 {w}" for w, ok in (("深度", pl.digest(s["depth"]) == rec["eye_depth_sha"][n]), ("真轮廓", np.array_equal(np.packbits(s["who"] == pl.PLATE), rec["eye_truth"][n]))) if not ok]
        apart += pl.digest(s["rgb"]) != rec["eye_rgb_sha"][n]
        if rgb is not None:
            most = max(most, int(np.abs(rgb[n].astype(int) - s["rgb"]).max()))
            bad += [] if pl.digest(rgb[n]) == rec["eye_rgb_sha"][n] else [f"{t['file']} 第 {n} 张整张彩色和摘要不同"]
    return bad, len(rec["eye_n"]), 0 if rgb is None else len(rgb), most, apart


def redrawn():
    with get_context("spawn").Pool(4, set_base, (str(BASE),)) as pool:
        res = pool.map(redraw_one, thirty(), chunksize=1)
    bad, frames, colour, most = [b for r in res for b in r[0]], sum(r[1] for r in res), sum(r[2] for r in res), max(r[3] for r in res)
    return "画的就是那一刻：新看图三格的 400～409 照存下的状态另开场景重画，深度、真轮廓逐张相同；400、401 整张彩色最多差 1 级", not bad and most <= 1 and len(res) == 30 and colour > 0 and sum(r[2] > 0 for r in res) == 6, f"{len(res)} 局、{frames:,} 张；整张彩色 {colour:,} 张，最多差 {most} 级；彩色摘要不同的 {sum(r[4] for r in res)} 张 {bad[:3] or ''}"


def set_base(p):
    global BASE
    BASE = Path(p)


def replay_one(t):
    """真的模型，照存下的报告重放：真盘子换成乱码；再反过来证一次。"""
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import see_synth as ss
    from cerebel.evaluation import shape_run as xr
    if "kit" not in HELD:
        HELD["kit"], HELD["scene"] = batch.rig()[0], LiberoGoalScene(pd.TASK)
    kit, scene, rec = HELD["kit"], HELD["scene"], xt.load(BASE / xd.path(t))
    again = lambda **kw: ss.replay_differs(rec, xr.replay(kit, rec, t, scene.state_spec, scene.control_spec, **kw))
    return xd.path(t), again()[0], again(raw_rule=True)[1]


def replayed():
    with get_context("spawn").Pool(4, set_base, (str(BASE),)) as pool:
        return replay_item(pool.map(replay_one, thirty(), chunksize=1))


def replay_item(res):
    bad, turned = [f"{p} {w}" for p, w, _ in res if w], sum(n for *_, n in res)
    return "真盘子换成乱码（历史里的也换），照存下的报告重放中间层：每一步的命令、收到的、规则乙、报的事逐位相同；反证：故意让规则乙读换以前的盘子，区域或者计数有变化", not bad and turned > 0 and len(res) == 30, f"{len(res)} 局 {bad[:3] or ''}；反证 {turned:,} 步有变化，{sum(n > 0 for *_, n in res)} 局"


def recount(extra=()):
    p = subprocess.run([sys.executable, str(ELSE), str(BASE), *extra], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def differ(R, other):
    """报表的数和另写的比：整数、真假、说法、精确分数完全一样；浮点数差不到 1e-9→ (不同的, 比了几个)。"""
    mine = {k: v for k, v in R.items() if k != "判"} | {"判": {k: v for k, v in R["判"].items() if k != "说"}}
    a, b = xt.st.leaves(tame(mine)), xt.st.leaves(tame(other))
    same = lambda x, y: abs(x - y) < 1e-9 if type(x) is float and type(y) is float else type(x) is type(y) and x == y
    return [k for k in sorted({*a, *b}) if k not in a or k not in b or not same(a[k], b[k])], len(b)


def golden_same():
    lack = [g for g in GOLDENS if not Path(g).exists()]
    if lack:
        return False, f"还没有录：{'、'.join(lack)}"
    good = 0
    for g in GOLDENS:
        p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), GOLDEN, g], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
        good += p.returncode == 0 and sum(x.startswith("相同") for x in p.stdout.splitlines()) == 10
    return good == len(GOLDENS), f"{'、'.join(Path(g).name for g in GOLDENS)} {good} 次各 10 组相同"


def verify(n_jobs=14):
    """每一条都核完再一起看，有一条不过就停、不写报表。"""
    batch.need_clean()
    commits = {load_json(plan_of(b))["commit"] for b in xd.BATCHES}
    before, many = sealed()
    X, num = xt.registered(), xt.rules()
    bad, n, owed, rows, timed, offsets = audit(X, n_jobs)
    items = items_of(bad, n, owed)
    clock, told = clock_item(timed) if timed else (["8. 钟没有写快", False, "计时的没有"], {})
    with ThreadPoolExecutor(4) as pool:                             # 这四样都是另起进程的，一起跑
        other, drawn, played, gold = (pool.submit(f) for f in (recount, redrawn, replayed, golden_same))
        (other, err), drawn, played, (gold, gold_say) = other.result(), drawn.result(), played.result(), gold.result()
    R = xt.report(rows, num) if len(rows) == len(X) else None
    diff, compared = differ(R, other["数"]) if R and other else ([err or "没有跑齐"], 0)
    after, _ = sealed()
    synth, listed = load_json(BASE / "synth/report.json"), {x["path"] for x in X}
    there = {str(p.relative_to(BASE)) for b in xd.BATCHES for p in (BASE / b / "steps").glob("*.npz")}
    same = [e for e in range(400, 600) if offsets.get(("truth", e)) and offsets["truth", e] == offsets.get(("shape", e)) == offsets.get(("see", e))]
    free = {load_json(plan_of(b))["free"] for b in xd.BATCHES}
    steps = f"{other['逐步']['局']:,} 局、{other['逐步']['步']:,} 步、{other['逐步']['张']:,} 张 {other['逐步']['不同'][:3] or ''}" if other else err
    items += [["2. 拿起才滑，同编号的真值、新看图、旧看图，登记的是同一个向量", len(same) == 200, f"{len(same)} 个编号"], [*drawn], [*played],
              ["4. 另写的脚本逐步重算：模板、每一张的对、五种状态、重找的钟、到手步，旧看图照 W 的规矩；每步换进去的数、规则乙、报在第几步、为什么停，P 的门、认、三本账、喂的、实发的命令", other is not None and not other["逐步"]["不同"] and other["逐步"]["局"] == len(X), steps],
              ["4. 另写的脚本重算报表里的每一个数和六条判据（区间的端点是精确分数）", not diff and compared > 0, f"{compared:,} 个 {diff[:3] or ''}"], clock, ["8. 晚于钟的几张，另写的脚本数的相同", other is not None and bool(timed) and other["晚于钟"] == told["晚于钟"], str(other and other["晚于钟"])], alone(),
              ["7. 少占显存：先核再用，几批一样", free == {decided()}, f"{'许用，用了' if decided() else '不许用，照旧'}；{'；'.join(f'{a} {c}' for a, _, c in load_json(BASE / 'logs/memory.json')['items'])}"],
              ["5、6. 合成检查：手算例，假批次，故意弄错的每一种都查得出", synth["passed"], f"{len(synth['items'])} 项全过，弄错 {synth['mutants']} 种；{synth['counter']}"], ["没有多出来的文件；几批同一个提交，和合成检查、少占显存那一条的代码相同", there == listed and len(commits) == 1 and not before_run(next(iter(commits))), f"{len(there):,} 个文件；提交 {'、'.join(c[:7] for c in commits)} {before_run(next(iter(commits))) or ''}"],
              ["设计原文没有变", xt.st.sha_of(xt.design()) == xt.SHA, f"{xt.BYTES:,} 字节"], ["旧记录照封存清单没有变，用以前、用完以后各核一遍；看图模型的权重也没有变", not before and not after and not weights() and many == 5449, f"{many:,} 个文件"], ["golden 10 组不变", gold, gold_say], ["输出不到 15 GB", room() < xd.FULL_DISK, f"{room() / 1e9:.2f} GB"]]
    passed = all(ok for _, ok, _ in items)
    print("\n".join(table(items)))
    if not passed:
        print("\n有问题的（前 12 条）：", *[f"- {a} {b} {c}" for a, b, c in bad[:12]], *([] if not diff else [f"- 数不同的 {len(diff)} 个：{diff[:12]}"]), "核对没有全过：停。没有写报表", sep="\n")
        return False
    out = BASE / "report"
    batch.write_new({out / "report.json": dump({"R": R, "items": items, "clock": told, "commit": next(iter(commits)), "report commit": batch.head(), "predictions": xt.predictions(R), "queue": [q for b in xd.BATCHES for q in queue_of(b)], "memory": load_json(BASE / "logs/memory.json")}), out / "rows.json": dump([{k: v for k, v in r.items() if k not in ("miss", "hand", "slid", "errs", "lean")} for r in rows]), out / "report.md": page(R, items, told)})
    print(f"\n核对 {len(items)} 项全过。报表写在 {out}/")
    return True


# ======================================================================
# 报表的样子
# ======================================================================
def page(R, items, told):
    V, A, G, S, num, C = R["判"], R["各支"], R["半路没了"], R["三格新看图"], xt.rules(), R["六条"]
    f, yes = lambda v, k=2: "—" if v is None else f"{float(v):.{k}f}", lambda b: "过" if b else "**没过**"
    band = lambda c: f"{float(c['diff']):+.2f}（{float(c['lo']):+.2f}～{float(c['hi']):+.2f}）"
    dist = lambda d, k=1: f"{f(d.get('中位'), k)} / {f(d.get('95%'), k)}"
    most = lambda d, k=1: f"{dist(d, k)} / {f(d.get('最大'), k)}"
    ids = lambda v: "、".join(f"{e:03d}" for e in v) or "没有"
    see, share = S["看清"], 100 * S["说对"] / S["报了"] if S["报了"] else 0
    big = 100 * see["超过 10 毫米"] / see["对上了"] if see["对上了"] else 0
    L = ["# 认整个形状（X）· 报表", "", "差都是百分点，同编号配对，按起点整簇重抽的 95% 区间；距离是毫米，水平的。", "", "## 六条判据", ""]
    L += hs.table(["判据", "线", "数", "结果"], [["一、放得成（新看图 − 真值，三格）", f"下界 > {num.lines['一']:+.0f}", band(C["一"]), yes(V["一"])],
                                                  ["二、自己说得准，也说得出", f"报了的至少 95% 说对；至少 {num.many}/{num.of}；新看图 − 真值下界 > {num.lines['二']:+.0f}", f"{S['说对']}/{S['报了']}（{share:.1f}%），{yes(V['二 分'][0])}；{S['说对']}/{S['局']}，{yes(V['二 分'][1])}；{band(C['二'])}，{yes(V['二 分'][2])}", yes(V["二"])],
                                                  ["三、说看清了，就真看清了", "对上了的里超过 10 毫米的不超过 0.1%；没有一局连着 5 张", f"{see['超过 10 毫米']} / {see['对上了']:,} 张（{big:.3f}%），{yes(V['三 分'][0])}；最长连着 {see['最长连着超过']} 张，{yes(V['三 分'][1])}", yes(V["三"])],
                                                  ["四、滑开的时候，没有差出 5 个点（放成，新看图 − 旧看图）", f"下界 > {num.lines['四']:+.0f}", band(C["四"]), yes(V["四"])], ["五、碰倒别的（新看图 − 真值，末帧）", f"上界 < {num.lines['五']:+.0f}", band(C["五"]), yes(V["五"])], ["六、没了就停", f"报“放好了”0 局；停对至少 {num.stop}/40", f"{G['报放好了']} 局；{G['停对']}/{G['局']}", yes(V["六"])]])
    L += ["", f"照写死的：**{V['说']}**。", "", "## 每格每支", ""]
    L += hs.table(["格 · 支", "放成", "报了“放好了”", "说对", "放成了没报", "误停", "没拿起来", "碰倒别的"], [[k, f"{d['放成']}/{d['局']}", d["报了"], d["说对"], d["放成了没报"], len(d["误停"]), len(d["没拿起来"]), d["碰倒别的"]] for k, d in A.items()])
    L += ["", "没说对的，一局只归一类：", ""] + hs.table(["格 · 支", *xt.WHY], [[k, *(d["没说对"][w] for w in xt.WHY)] for k, d in A.items()])
    L += ["", "误停的逐局：" + ("；".join(f"{k} {ids(d['误停'])}" for k, d in A.items() if d["误停"]) or "没有") + "。没拿起来的：" + ("；".join(f"{k} {ids(d['没拿起来'])}" for k, d in A.items() if d["没拿起来"]) or "没有") + "。", "", "## 各对的差（只描述，没有校正）", ""]
    L += hs.table(["", "差（95% 区间）", "多几局", "少几局", "McNemar"], [[k, band(c), c["多"], c["少"], f(c["McNemar"], 3)] for k, c in {**{f"第{k}条": v for k, v in C.items()}, **R["别的差"]}.items()])
    new, old = A["拿起才滑 新看图"], A["拿起才滑 旧看图"]
    L += ["", "## 拿起才滑：新看图和旧看图并排（只描述）", ""] + hs.table(["", "新看图", "旧看图"], [["放成", new["放成"], old["放成"]], ["报了“放好了”", new["报了"], old["报了"]], ["说对", new["说对"], old["说对"]], ["放成了没报", new["放成了没报"], old["放成了没报"]], ["报在第几步（中位 / 95%）", dist(new["报在第几步"], 0), dist(old["报在第几步"], 0)]])
    L += ["", *(f"- {k}：新看图救回 {len(v['救'])} 局（{ids(v['救'])}），丢了 {len(v['丢'])} 局（{ids(v['丢'])}）。" for k, v in R["并排"].items())]
    L += ["", "## 报错的，逐局", ""] + (hs.table(["格", "支", "编号", "第几步报", "碗离真盘子", "哪一类"], [[xt.SAY[c], xt.SAY[w], f"{e:03d}", at, f(off, 1), why] for c, w, e, at, off, why in R["报错的"]]) if R["报错的"] else ["没有。"])
    mine = {k: d for k, d in A.items() if "看清" in d} | {"三格合起来": S}
    L += ["", "## 说看清了的，差多少（第三条数的那些张：拿起来的下一张到停下那一步）", ""] + hs.table(["", "张", "对上了", "差（中位 / 99% / 最大）", "超过 10 毫米", "没对上", "最长连着几张没对上", "没对上、留着旧位置的差（中位 / 95% / 最大）", "一张都没有没对上的局"],
                                                                  [[k, f"{s['张']:,}", f"{s['对上了']:,}（{100 * s['对上了'] / max(s['张'], 1):.2f}%）", f"{f(s['差'].get('中位'), 2)} / {f(s['差'].get('99%'), 2)} / {f(s['差'].get('最大'), 2)}", s["超过 10 毫米"], s["没对上"], s["最长连着没对上"], most(s["留着旧位置的差"]), s["一张都没有没对上的局"]] for k, d in mine.items() for s in (d["看清"],)])
    far = S["没对上最久的"]
    L += ["", f"没对上最久的：{f'{xt.SAY[far[0]]} {far[1]:03d}，从第 {far[3]} 张起连着 {far[2]} 张' if far else '没有'}。没对上的各是：{'、'.join(f'{k} {v}' for k, v in S['歪']['没对上的各是'].items())}。"]
    L += ["", "## 歪几度（同样那些张里对上了的；中位 / 95% / 最大）", ""] + hs.table(["", "对出来的", "真的", "两根轴的夹角", "没对上的：看得见几成（中位）", "没对上的：真盘子歪几度"], [[k, *(most(d["歪"][w], 2) for w in ("对出来的", "真的", "两根轴的夹角")), f(d["歪"]["没对上的看得见几成"].get("中位"), 2), most(d["歪"]["没对上的真盘子歪几度"], 2)] for k, d in mine.items()])
    eyed = {k: d for k, d in A.items() if "状态" in d}
    L += ["", "## 状态各几张（全部的张）", ""] + hs.table(["格 · 支", *xt.KIND], [[k, *(f"{v:,}" for v in d["状态"].values())] for k, d in eyed.items() if "看清" in d]) + ["", "旧看图照 W 的六种：" + "、".join(f"{k} {v:,}" for k, v in old["状态"].items()) + "。"]
    L += ["", "## 什么时候找、从头对、显存", ""] + hs.table(["格 · 支", "按名字重找 / 找到", "找回来当张就对上了", "从头对过（张）", "一张最多几轮", "一局最多用多少显存，MB（中位 / 最大）"], [[k, " / ".join(map(str, d["按名字重找"])), d.get("找回来的当张对上了", "—"), d.get("从头对过", "—"), d.get("一张最多几轮", "—"), f"{f(d['显存最多'].get('中位'), 0)} / {f(d['显存最多'].get('最大'), 0)}" if "显存最多" in d else "—"] for k, d in {**eyed, "三格新看图合起来": S}.items()])
    mem = load_json(BASE / "logs/memory.json")
    L += ["", "少占显存那一条（W 的原位 260、261 接着看，一局的最多，MB）：" + "；".join(f"{k} {'、'.join(str(v['最多']) for v in p)}" for k, p in mem["MB"].items()) + f"。{'许用，新的眼睛都用了' if mem['use'] else '不许用，照旧'}。旧看图那个进程不清零，不拿来比。"]
    L += ["", "## 停下那一步，手上的差拆开（拿起来了的局；中位 / 95% / 最大；三个数各自取的，不相加）", ""] + hs.table(["格 · 支", "手上的离真盘子", "手上那一眼，量的时候就偏的", "那以后真盘子挪了的"], [[k, *(most(d["拆"][w]) for w in ("停下时手上的离真盘子", "那一眼就偏的", "那以后真盘子挪了的"))] for k, d in {**eyed, "三格新看图合起来": S}.items()])
    L += ["", "## 报的时候手上的数有多旧（中位 / 95%）", ""] + hs.table(["格 · 支", "最新那份几步以前拍的", "它和手上那一眼差几步", "手上那一眼几步以前", "手上那一份的状态", "多等过的局", "多等了几步", "手上的差，每一步的"], [[k, *(dist(d["报的时候"][w], 0) for w in ("最新那份几步以前拍的", "它和手上那一眼差几步", "手上那一眼几步以前")), "、".join(f"{a} {b}" for a, b in d["报的时候"]["手上那一份的状态"].items() if b), d["报的时候"]["多等过的局"], dist(d["报的时候"]["多等了几步"], 0), most(d["手上的差"])] for k, d in eyed.items()])
    L += ["", "## 什么时候报、停在哪（中位 / 95%）", ""] + hs.table(["格 · 支", "谓词头一次成立", "报在第几步", "从头一次成立到报", "碗最后离真盘子", "门关在第几步", "最后认的离那一刻的真盘子", "门比真值那支早 / 晚几局"], [[k, dist(d["谓词头一次成立"], 0), dist(d["报在第几步"], 0), dist(d["从头一次成立到报"], 0), dist(d["碗最后离真盘子"]), dist(d["门关在第几步"], 0), dist(d["最后认的离真盘子"]), f"{d['门比真值那支']['早']} / {d['门比真值那支']['晚']}" if "门比真值那支" in d else "—"] for k, d in A.items()])
    yn = lambda b: "—" if b is None else "是" if b else "否"
    L += ["", "## 半路没了，逐局", "", f"停对 {G['停对']}/{G['局']}，报“放好了” {G['报放好了']} 局，没拿起来 {G['没拿起来']} 局。", ""] + hs.table(["编号", "第几步拿起来", "报的是什么", "第几步", "拿起来以后几步", "停满时两指都碰着碗", "张过爪", "停对"], [[f"{e:03d}", "—" if c is None else c, k, n, "—" if d is None else d, yn(b), yn(o), yn(ok)] for e, c, k, n, d, b, o, ok in G["逐局"]])
    N = R["一开始就没有"]
    L += ["", "## 一开始就没有，逐局", "", f"一步没动、报没看到盘子的 {N['没动、报没看到']}/{N['局']}。", ""] + hs.table(["编号", "报的是什么", "走了几步"], [[f"{e:03d}", k, n] for e, k, n in N["逐局"]])
    L += ["", "## 计时（单进程 10 局，毫秒，连对形状）", ""] + hs.table(["", "张", "中位", "95%", "最慢"], [[k, *(["没有考到", "", "", ""] if isinstance(v, str) else [v["个"], f(v.get("中位"), 1), f(v.get("95%"), 1), f(v.get("最大"), 1)])] for k, v in told.items() if k != "晚于钟"])
    P = xt.predictions(R)
    L += ["", f"赶不上写死的到手步的 {told['晚于钟'][0]} / {told['晚于钟'][1]:,} 张。", "", "## 预测", "", f"成立 {sum(p[4] for p in P)}/{len(P)}：Claude {sum(p[4] for p in P if p[0] == 'Claude')}/7，Astra {sum(p[4] for p in P if p[0] == 'Astra')}/7。", ""] + hs.table(["谁", "第几条", "说的", "实际", "成立"], [[a, b, c, d, "是" if e else "否"] for a, b, c, d, e in P])
    return "\n".join(L + ["", "## 核对", ""] + table(items)) + "\n"


# ======================================================================
# 图：照登记写死的挑
# ======================================================================
def chosen(rows, arrive):
    """arrive(行, 第几张) → 那一张走完第几步到手。→ [(哪一局, 第几步, 说的是什么)]；没有的那张第几步是 None。"""
    at = {(r["batch"], r["cell"], r["arm"], r["episode"]): r for r in rows}
    mine = [r for c in xt.CELLS for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, xt.SHAPE)]
    out = []
    for c in xt.CELLS:
        r = at["main", c, xt.SHAPE, 400]
        out += [(r, r["changed"], "拿起来那一步"), (r, r["steps"] if r["event"] == xt.PLACED else None, "报“放好了”那一步")]
    r = next((r for r in mine if r["event"] == xt.PLACED and not r["right"]), None)
    out.append((r, r and r["steps"], f"报错的（{r['wrong']}），报的那一步" if r else "报错的"))
    far = xt.farthest(mine)
    if far is None:
        out.append((None, None, "没对上最久的"))
    else:
        r = at["main", far[0], xt.SHAPE, far[1]]
        n = arrive(r, far[3])
        out.append((r, min(n, r["steps"]), f"没对上最久的，从第 {far[3]} 张起连着 {far[2]} 张没对上，" + ("头一张到手的那一步" if n <= r["steps"] else "头一张到停下还没到手，画停下那一步")))
    r = at["gone", "here", xt.SHAPE, 400]
    return out + [(r, r["steps"] if r["event"] == xt.VANISHED else None, "半路没了，停住那一步")]


def figs(n_jobs=14):
    from PIL import Image, ImageDraw, ImageFont

    from cerebel.evaluation import plate as pl
    from cerebel.perception.place import Lens, shrink
    out = BASE / "report/figs"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    X = [x for x in xt.registered() if x["arm"] == xt.SHAPE and x["batch"] in ("main", "gone")]
    rows = audit(X, n_jobs)[3]
    where = lambda r: BASE / f"{r['batch']}/steps/{r['cell']}_{r['arm']}_ep{r['episode']:03d}.npz"
    picks = chosen(rows, lambda r, m: int(np.load(where(r))["eye_a"][m]))
    out.mkdir(parents=True)
    font = next((ImageFont.truetype(p, 18) for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc") if Path(p).exists()), None) or ImageFont.load_default()
    edge, stage, told = lambda m: m & ~shrink(m), pl.Stage(), []
    for i, (r, n, why) in enumerate(picks):
        if n is None:
            told.append([None, f"{'' if r is None else xt.SAY[r['cell']] + ' ' + format(r['episode'], '03d') + ' '}{why}：没有"])
            continue
        path = where(r)
        rec, whole = xt.load(path), BASE / r["batch"] / "full" / path.name
        stage.open({"cell": "here", "source": str(path)})
        im = np.array(np.load(whole)["rgb"][n] if whole.exists() else stage.shoot(n)["rgb"])
        k, of = int(rec["hand_k"][n]), int(rec["hand_of"][n])
        lens, size = Lens(rec["cam_pos"], rec["cam_mat"], float(rec["cam_fovy"]), pd.SIZE), pd.SIZE
        ring = lambda m: np.unpackbits(rec["eye_ring"][m]).reshape(size, size).astype(bool)

        def pixel(p):
            """世界里的点 → (列, 行)。"""
            d = (np.asarray(p) - lens.pos) @ lens.mat
            return size / 2 - lens.focal * d[..., 0] / d[..., 2] - 0.5, size / 2 + lens.focal * d[..., 1] / d[..., 2] - 0.5
        first, depth = ring(0), np.zeros((size, size), np.float32)
        depth[first] = rec["eye_inside"][:int(rec["eye_inside_n"][0])]
        o, rim = lens.points(shrink(first), depth).mean(0), lens.points(edge(shrink(first)), depth)
        shape = (rim - o) @ rec["eye_turn"][of].T + o + rec["eye_move"][of] / 1000      # 第 0 张的边，照手上那一眼对出来的姿态搬过去
        im[edge(np.unpackbits(rec["eye_truth"][n]).reshape(size, size).astype(bool))] = (0, 220, 0)
        im[edge(ring(k))] = (255, 0, 255)
        c, v = (np.clip(np.round(a).astype(int), 0, size - 1) for a in pixel(shape))
        im[v, c] = (0, 200, 255)
        big = Image.fromarray(im).resize((1024, 1024), Image.NEAREST)
        draw = ImageDraw.Draw(big)
        x, y = (2 * float(a) + 1 for a in pixel(np.r_[rec["hand_plate"][n][:2], rec["eye_pos"][of][2]]))
        draw.line((x - 12, y, x + 12, y), fill="yellow", width=3)
        draw.line((x, y - 12, x, y + 12), fill="yellow", width=3)
        sheet = Image.new("RGB", (1024, 1024 + 116), "white")
        sheet.paste(big, (0, 116))
        gap = 1000 * float(np.hypot(*(rec["hand_plate"][n] - rec["state_obj_pos"][n, 3])[:2]))
        say = f"{xt.SAY[r['cell']]}{'·半路没了' if r['batch'] == 'gone' else ''} {r['episode']:03d} 第 {n} 步（{why}）"
        more = f"手上最新的是第 {k} 张（{xt.KIND[rec['hand_kind'][n]]}），盘子的位置是第 {of} 张对出来的" + (f"，离这一刻的真盘子 {gap:.1f} 毫米" if gap < 300 else "，盘子已经不在")
        ImageDraw.Draw(sheet).text((8, 4), f"{say}\n{more}\n画面是走完第 {n} 步的真场景{'' if whole.exists() else '（从镜像重画）'}；绿 = 这一刻看得见的真轮廓\n紫 = 第 {k} 张看到的圈，青 = 第 {of} 张对出来的形状，黄十字 = 手上的盘子位置；都是这一步已经到手的", fill="black", font=font)
        name = f"{i + 1}_{r['batch']}_{r['cell']}_ep{r['episode']:03d}_n{n:03d}.png"
        sheet.save(out / name)
        told.append([name, f"{say}：{more}"])
    stage.close()
    (out / "list.json").write_text(dump(told))
    print(*[f"{a or '（没有图）'}：{b}" for a, b in told], sep="\n")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=xd.OUT)
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("what", choices=["synth", "memory", "run", "gate", "verify", "figs", "worker"])
    p.add_argument("rest", nargs="*")
    a = p.parse_args()
    BASE = Path(a.out)
    if a.what == "synth":
        from cerebel.evaluation import shape_synth
        ok = shape_synth.main(BASE / "synth", sys.modules["__main__"])
    elif a.what == "worker":
        worker(a.rest[0], int(a.rest[1]), int(a.rest[2]))
        ok = True
    elif a.what == "run":
        ok = run(a.rest[0], a.jobs)
    elif a.what == "gate":
        ok = {"old": gate_old, "fed": gate_fed}[a.rest[0]](a.jobs or 14)
    else:
        ok = memory() if a.what == "memory" else {"verify": verify, "figs": figs}[a.what](a.jobs or 14)
    sys.exit(0 if ok else 1)
