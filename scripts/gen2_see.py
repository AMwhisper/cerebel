"""照眼睛走（W）的运行入口。设计、判据、登记见 docs/gen2/see.md，跑批用的数在 evaluation/see_design.py；核对那边的清单、门槛从设计原文和登记里读（see_stats.py）。

    python scripts/gen2_see.py spot            # 藏盘子的地方：固定场景走 320 步，看它动不动、碰着什么、画面里有没有（写代码那次提交以前做的）
    python scripts/gen2_see.py synth           # 合成检查：手算例，故意弄错，假批次从头走完报表再弄坏
    python scripts/gen2_see.py run check       # 核对用的 40 局；run time：单进程计时 10 局
    python scripts/gen2_see.py gate check      # 核对第 2 条（twice 的 000～009）、第 10 条，再照这 50 局估正式要多久、显存硬盘要多少
    python scripts/gen2_see.py run first       # 正式里先跑的 30 局看真值的
    python scripts/gen2_see.py gate first      # 核对第 3 条（喂真值的对这 30 局）、这 30 局的第 2 条
    python scripts/gen2_see.py run main|gone|none
    python scripts/gen2_see.py verify          # 从头核，出五条判据和全部报表 → report/
    python scripts/gen2_see.py figs            # 照登记写死的挑图 → report/figs/
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_see/<哪一次>，动手以前和每次提交以后各录一次；verify 会核）

输出在 runs/gen2_see/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录只读，用以前、用完以后各照封存清单核一遍。中断了用同一条命令续跑：先把已有的逐个读一遍，坏的挪开留着。核对全过以前不露判据的数，也不露放成、说对了几局。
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
from cerebel.evaluation import see_stats as st
from cerebel.evaluation.batch import load_json
from cerebel.perception.look import FILES, WEIGHTS

BASE = Path(sd.OUT)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", [f"runs/refactor_golden/gen2_see/{x}" for x in ("before", "registered", "code")]
ELSE = Path(__file__).with_name("gen2_see_recount.py")
DESKTOP = ("gnome-remote-desktop", "gnome-shell", "Xorg", "Xwayland")      # 系统自己的桌面程序，不是我们开的，停不了；计时的时候别的一个都不许有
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
        for path, (n, own) in sd.SEALS.items():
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


def set_down():
    """老地方的高度、朝向，另用 h5py 从示教重算 → 核对的一项。"""
    import h5py
    with h5py.File("data/cerebel/libero_goal_states.hdf5", "r") as f:
        g = f["put_the_bowl_on_the_plate"]
        keep = sorted((d for d in g if d not in ("demo_32", "demo_38")), key=lambda s: int(s.split("_")[1]))
        P, Q = np.array([g[d]["obj_pos"][0, 3] for d in keep], float), np.array([g[d]["obj_quat"][0, 3] for d in keep], float)
    w, v = np.linalg.eigh(Q.T @ Q)
    q = v[:, np.argmax(w)] * np.sign((Q @ v[:, np.argmax(w)]).sum())
    z, far = float(P.mean(0)[2]), 1000 * np.abs(P[:, :2].mean(0) - [48.57 / 1000, -19.22 / 1000]).max()
    ok = len(keep) == 48 and z == sd.Z == st.rules().z and np.abs(q - sd.Q).max() < 1e-12 and far < 0.01
    return "老地方的高度、朝向：另从示教第 0 帧重算（去掉 demo_32、demo_38），和写死的相同；水平和 N 用的是同一个出处", ok, f"{len(keep)} 条，{z!r}，朝向最多差 {np.abs(q - sd.Q).max():.1e}，水平差 {far:.4f} 毫米"


# ======================================================================
# 藏盘子的地方
# ======================================================================
def spot():
    from cerebel.envs.libero import NOOP, LiberoGoalScene
    from cerebel.envs.libero.camera import Camera
    from cerebel.evaluation.see import under
    scene = LiberoGoalScene(pd.TASK, substeps=True)
    scene.reset(scene.init_states[0], seed=309000)
    ph = scene.physics
    under(ph)
    P, on, other, pixels, cam = [np.array(ph.data.body_xpos[ph.model.body_name2id(ph.object_root_body("plate_1"))])], set(), np.array(scene.state()["obj_pos"][:3]), 0, None
    for n in range(320):
        P.append(scene.step(NOOP)["obj_pos"][3].copy())
        on |= ph.contacts_of("plate_1")
        if n in (0, 19, 319):
            cam = Camera(scene, pd.CAMERA, pd.SIZE)
            pixels += int(cam.of(cam.shoot()[2], ph.object_root_body("plate_1")).sum())
            cam.close()
    P, moved = np.array(P), 1000 * float(np.abs(scene.state()["obj_pos"][:3] - other).max())
    still = 1000 * float(np.linalg.norm(P[21:] - P[20], axis=1).max())
    scene.close()
    ok = still < 1 and on == {"world"} and pixels == 0 and moved < 0.01
    print(f"放在 {sd.UNDER}，落稳以后 {P[20].round(6).tolist()}；头 20 步动了 {1000 * np.linalg.norm(P[20] - P[0]):.4f} 毫米，以后 300 步最多动 {still:.6f} 毫米；碰着 {sorted(on)}；画面里 {pixels} 个像素；别的东西最多动 {moved:.6f} 毫米；{'可以用' if ok else '不行'}")
    return ok


# ======================================================================
# 跑
# ======================================================================
group = lambda t: "eye" if t["arm"] in sd.EYED else "blind"
plan_of = lambda b: BASE / b / "plan.json"


def part(name):
    """命令里说的哪一份 → (哪一批, 清单里的哪几项)。"""
    if name == "first":
        return sd.MAIN, [t for t in sd.tasks(sd.MAIN) if sd.early(t)]
    return name, sd.tasks(name)


def room():
    return sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file())


def sound(jobs, out):
    """接着跑以前，已有的逐个读一遍；读不出来的挪开留着 → 挪开的。"""
    broken = []
    for t in jobs:
        p = out / t["file"]
        if p.exists():
            try:
                st.load(p)
            except Exception:
                q = p.with_name(p.name + f".broken{int(time.time())}")
                p.rename(q)
                broken.append(str(q))
    return broken


def card(what="compute-apps=pid,process_name,used_memory", kind="query-"):
    return [x.strip() for x in subprocess.run(["nvidia-smi", f"--{kind}{what}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()]


def before_run(commit=None):
    """每次开跑以前：合成检查过了、代码没变，几批同一个提交，旧记录、权重没变 → 问题。"""
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        return ["合成检查还没有过"]
    bad = [] if batch.same_code(load_json(p)["commit"]) else ["合成检查之后改过代码：先重做"]
    bad += [f"几批要在同一个提交上跑：现在的提交和 {b} 的不同" for b in sd.BATCHES if plan_of(b).exists() and load_json(plan_of(b))["commit"] != (commit or batch.head())]
    return bad


def run(name, n_jobs=None):
    batch.need_clean()
    bad = before_run()
    order = {"time": (), "check": (), "first": ("check",), "main": ("first",), "gone": ("first",), "none": ("first",)}[name]
    bad += [f"{w} 那一关还没有过" for w in order if not (BASE / f"gate_{w}.json").exists() or not load_json(BASE / f"gate_{w}.json")["passed"]]
    if not bad:
        old, n = sealed()
        bad = old + weights() + (["输出超过 15 GB：停"] if room() > sd.FULL_DISK else [])
        print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not old else old}", flush=True)
    if bad:
        raise SystemExit("；".join(bad))
    b, jobs = part(name)
    out = BASE / b
    from cerebel.evaluation import handoff_design as hd
    plan = {"batch": b, "commit": batch.head(), "design_sha256": sd.DESIGN_SHA256, "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "ema": hd.CKPT_EMA, "weights": {k: WEIGHTS[k][1] for k in ("gdino", "sam")}, "tasks": sd.tasks(b)}
    if plan_of(b).exists():
        if load_json(plan_of(b)) != json.loads(json.dumps(plan)):
            raise SystemExit(f"{plan_of(b)} 与这次的提交或清单不同：不能接着跑，也不覆盖")
        broken = sound(jobs, out)
        print(f"已有的读了一遍，坏的挪开了 {len(broken)} 个 {broken}", flush=True)
    else:
        batch.write_new({plan_of(b): json.dumps(plan, ensure_ascii=False, indent=1)})
        broken = []
    ok = True
    for g in ("blind", "eye"):                                      # 看真值的先跑完，再跑看图的
        todo = batch.missing(out, [t for t in jobs if group(t) == g])
        if todo:
            ok = launch(name, b, g, len(todo), 1 if name == "time" else min(n_jobs or sd.JOBS[g], sd.JOBS[g], len(todo)), plan["commit"], broken) and ok
    return ok


def launch(name, b, g, many, n, commit, broken):
    out, t0, most, done = BASE / b, time.time(), [0], threading.Event()
    before = card()

    def look():
        while not done.wait(3):
            most[0] = max(most[0], int(card("gpu=memory.used")[0]))
    watcher = threading.Thread(target=look, daemon=True)
    watcher.start()
    print(f"{name} · {'看图' if g == 'eye' else '看真值'}的：还差 {many} 局；提交 {commit[:7]}；{n} 个进程", flush=True)
    procs = []
    for i in range(n):
        with open(out / f"worker_{name}_{g}{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--out", str(BASE), "worker", name, g, str(i), str(n)], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in procs]
    done.set()
    watcher.join()
    left = len(batch.missing(out, [t for t in part(name)[1] if group(t) == g]))
    with open(out / "queue.jsonl", "a") as f:
        f.write(json.dumps({"part": name, "group": g, "wall": round(time.time() - t0, 1), "jobs": n, "ran": many - left, "left": left, "codes": codes, "commit": commit, "card before": before, "card most": most[0], "broken": broken, "bytes": room()}) + "\n")
    print(f"{name} · {g}：{time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 局；显存最多 {most[0]} MB；输出一共 {room() / 1e9:.2f} GB", flush=True)
    return not left and not any(codes) and room() <= sd.FULL_DISK


def worker(name, g, i, n):
    from cerebel.evaluation import see as se
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    b, jobs = part(name)
    out = BASE / b
    todo = [t for t in [t for t in jobs if group(t) == g][i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    rig = se.Rig()
    with open(out / f"eye_{name}{i}.log", "a") as log:
        if g == "eye":
            rig.eye(log)
        for t in todo:
            if room() > sd.FULL_DISK:
                raise SystemExit("输出超过 15 GB：停")
            t0 = time.time()
            arrays, told, rgb = se.run(rig, kit, specs, t)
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
RULES = (("齐全", "齐全：照登记的清单，每个文件都在；编号、种子、起点、提交、模型、滑的向量，镜像的设施，长度"), ("对旧记录", "2. 看真值的和旧记录逐位相同，比到两边先结束的那一步：整份状态、实发的命令、策略给的命令、采样的步、随机数"), ("喂真值", "3. 镜像、眼睛都开着、喂真值的，和真值那支整局（含停住的 20 步）逐位相同"),
         ("收到的", "5. 中间层每一步收到的七项 = 真的状态，盘子那一行逐位等于从报告换算的（看真值的原样）"), ("送过什么", "5. 送给眼睛的只有图、深度、标定、名字；它的进程里没有不该有的模块"), ("接触", "7. 裁判直接读的接触，和子步记录器最后一个小拍的逐步相同"), ("谓词", "7. 裁判读的谓词，和逐步记录、几何对得上：成立的时候碗离真盘子不到 3 厘米、不比它低"), ("藏", "半路没了的：拿起来的下一步一次挪走，别的没动；以后不动，画面里一个像素都没有"), ("没动", "7. 一开始就没有的：一步都没有动，报的是没看到盘子"))
old_path = lambda p: p
QUAT = np.array(sd.Q)


def check_one(plans, x):
    """一局：照清单核到底，再数成一行。遇到不过的接着核。"""
    num, n, owed, bad, name = st.rules(), Counter(), Counter(), [], x["path"]
    p, b, w = BASE / name, x["batch"], x["arm"]
    walked, eyed = b != "none", w in (st.SEE, st.LATE, st.FED)
    owed.update({"齐全 局": 1, "对旧记录 局": x["old"] is not None, "喂真值 局": w == st.FED, "收到的 局": walked, "送过什么 局": eyed, "接触 局": walked, "谓词 局": walked, "藏 局": b == "gone", "没动 局": b == "none"})
    if not p.exists():
        return {"n": n, "owed": owed, "bad": [("齐全", name, "没有")], "row": None}
    rec = st.load(p)

    def did(rule, got, steps=None, unit="步"):
        bad.extend((rule, name, v) for v in got)
        n[f"{rule} 局"] += 1
        if steps is not None:
            n[f"{rule} {unit}"] += steps
    did("齐全", st.sourced(rec, x, plans[b]))
    if x["old"]:
        did("对旧记录", *st.as_old(rec, st.load(old_path(x["old"]))))
    if w == st.FED:
        twin = BASE / f"main/steps/{x['cell']}_truth_ep{x['episode']:03d}.npz"
        did("喂真值", st.as_twin(rec, st.load(twin)) if twin.exists() else ["真值那一局没有"], len(rec["flat"]) - 1)
    if eyed:
        did("送过什么", st.told_right(rec, x), len(rec["eye_n"]), "张")
    if "given" in rec:
        wrong, many = st.received(rec, x, num, QUAT)
        did("收到的", [f"第 {k} 步" for k in wrong[:3]], many)
        wrong, many = st.touched(rec)
        did("接触", [f"第 {k + 1} 步" for k in wrong[:3]], many)
        won, O = rec["judge"][:, 0], rec["state_obj_pos"][1:]
        own = rec["own"][rec["held"] == 0] == 1
        far = np.hypot(*(O[:, 0] - O[:, 3])[:, :2].T)
        did("谓词", (["和逐步记录不同"] if not np.array_equal(won[:len(own)], own) else []) + (["成立的时候碗不在盘子上"] if (won & ((far > 0.031) | (O[:, 0, 2] < O[:, 3, 2] - 0.001))).any() else []), len(won))
    if b == "gone":
        did("藏", st.hidden(rec, x, num))
    if b == "none":
        did("没动", [] if rec["meta"]["event"] == {"kind": st.UNSEEN, "step": 0} and len(rec["flat"]) == 1 and "action_cmd" not in rec and rec["eye_why"][0] != 0 else ["动了，或者报的不对"])
    late = st.behind(rec, num) if b == "time" else None
    return {"n": n, "owed": owed, "bad": bad, "row": st.brief(rec, x, num), "late": late, "sec": (rec["eye_sec"], rec["eye_still"], rec["eye_looked"]) if b == "time" else None}


def audit(X, n_jobs):
    """→ (问题, 核了多少, 应核多少, 各行, 计时那几局的)。"""
    plans = {b: load_json(plan_of(b)) for b in {x["batch"] for x in X}}
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_one, plans), X, chunksize=2)
    add = lambda k: sum((r[k] for r in res), Counter())
    return [b for r in res for b in r["bad"]], add("n"), add("owed"), [r["row"] for r in res if r["row"]], [(r["late"], r["sec"]) for r in res if r.get("late")]


def items_of(bad, n, owed, rules=RULES):
    """每一条：有没有问题，核够没有，核到的是 0 就算没过。"""
    out = []
    for rule, say in rules:
        mine, k = [b for b in bad if b[0] == rule], f"{rule} 局"
        counted = "、".join(f"{v:,} {c.split()[1]}" for c, v in n.items() if c.split()[0] == rule)
        out.append([say, not mine and n[k] == owed[k] > 0 and all(v > 0 for c, v in n.items() if c.split()[0] == rule), f"{counted or '一局都没核到'}{'' if n[k] == owed[k] else f'，应核 {owed[k]:,} 局'} {[f'{p} {v}' for _, p, v in mine[:3]] or ''}"])
    return out


def clock_item(timed):
    """第 10 条 → (项, 另报的各样)。"""
    late, many = (sum(v) for v in zip(*(a for a, _ in timed)))
    sec, still, looked = (np.concatenate([s[i][1:] for _, s in timed]) for i in range(3))
    first = np.array([s[0][0] + s[1][0] for _, s in timed])
    ms = 1000 * (sec + still)
    told = {"第 0 张": st.spreads(1000 * first), "平常的": st.spreads(ms[~looked]), "按名字重找的": st.spreads(ms[looked]) if looked.any() else "没有考到", "脚印那一段": st.spreads(1000 * still), "晚于钟": [late, many]}
    return ["10. 钟没有写快：计时的 10 局，当场量的从 0 排队，赶不上写死的到手步的不超过 1%", many > 0 and Fraction(late, many) <= st.rules().behind and len(timed) == 10, f"{late} / {many:,} 张；平常的中位 {told['平常的'].get('中位', float('nan')):.1f} 毫秒，最慢 {ms.max():.1f}；按名字重找的 {int(looked.sum())} 张"], told


def gate_check(n_jobs=14):
    """开正式以前：核对用的 50 局。只核 twice 的第 2 条、第 10 条和齐全，不看放成、说对。再估正式要多久。"""
    X = [x for x in st.registered() if x["batch"] in ("check", "time")]
    bad, n, owed, _, timed = audit(X, n_jobs)
    bad, owed = [b for b in bad if b[0] != "喂真值"], owed - Counter({"喂真值 局": 30})      # 喂真值的要等真值那 30 局跑完再核
    rules = [r for r in RULES if r[0] in ("齐全", "对旧记录", "收到的", "送过什么", "接触", "谓词")]
    clock, told = clock_item(timed)
    q = [json.loads(v) for b in ("check", "time") for v in (BASE / b / "queue.jsonl").read_text().splitlines()]
    pace = {g: sum(v["wall"] * v["jobs"] for v in q if v["group"] == g and v["jobs"] > 1) / k for g, k in (("eye", 30), ("blind", 10))}
    hours = (pace["eye"] * 850 / sd.JOBS["eye"] + pace["blind"] * 800 / sd.JOBS["blind"]) / 3600
    size = {g: np.mean([p.stat().st_size for b in ("check", "time") for t in sd.tasks(b) if group(t) == g and (p := BASE / sd.path(t)).exists()]) for g in ("eye", "blind")}
    disk = (size["eye"] * 850 + size["blind"] * 800) / 1e9 + 0.3
    fits = ["估正式的：不到 3 小时，不到 15 GB", hours < sd.HOURS and disk < 15, f"约 {60 * hours:.0f} 分钟（看图的一局 {pace['eye']:.1f} 进程秒，看真值的 {pace['blind']:.1f}），约 {disk:.2f} GB，显存最多见过 {max((v.get('card most', 0) for v in q), default=0)} MB"]
    return gate("check", [*items_of(bad, n, owed, rules), clock, fits], {"clock": told, "hours": hours, "disk": disk})


def gate_first(n_jobs=14):
    """喂真值的对先跑的 30 局，这 30 局对旧记录。"""
    X = [x for x in st.registered() if x["arm"] == st.FED or x["batch"] == "main" and x["arm"] == st.TRUTH and x["episode"] in sd.FIRST]
    bad, n, owed, _, _ = audit(X, n_jobs)
    return gate("first", items_of(bad, n, owed, [r for r in RULES if r[0] in ("齐全", "对旧记录", "喂真值", "收到的", "接触", "谓词")]), {})


def gate(name, items, more):
    passed = all(ok for _, ok, _ in items)
    print("\n".join(table(items)), f"\n这一关{'全过' if passed else '没有全过：停'}", sep="\n")
    p = BASE / f"gate_{name}.json"
    if passed:
        p.write_text(dump({"passed": True, "items": items, **more}))
    return passed


def thirty():
    """核对第 4、5 条的 30 局：三格看图的 200～209。"""
    return [t for t in sd.tasks(sd.MAIN) if t["arm"] == sd.SEE and t["episode"] in sd.FIRST]


HELD = {}


def redraw_one(t):
    from cerebel.evaluation import plate as pl
    stage = HELD.setdefault("stage", None) or pl.Stage()
    HELD["stage"] = stage
    path = str(BASE / sd.path(t))
    rec = st.load(path)
    stage.open({"cell": "here", "source": path})
    whole = BASE / "main/full" / Path(path).name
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
    """第 4 条。"""
    with get_context("spawn").Pool(4, set_base, (str(BASE),)) as pool:
        res = pool.map(redraw_one, thirty(), chunksize=1)
    bad, frames, colour, most = [b for r in res for b in r[0]], sum(r[1] for r in res), sum(r[2] for r in res), max(r[3] for r in res)
    return "4. 画的就是那一刻：看图三格的 200～209 照存下的状态另开场景重画，深度、真轮廓逐张相同；200、201 整张彩色最多差 1 级", not bad and most <= 1 and len(res) == 30 and colour > 0 and sum(r[2] > 0 for r in res) == 6, f"{len(res)} 局、{frames:,} 张；整张彩色 {colour:,} 张，最多差 {most} 级；彩色摘要不同的 {sum(r[4] for r in res)} 张 {bad[:3] or ''}"


def set_base(p):
    global BASE
    BASE = Path(p)


def replayed():
    """第 5 条后一半：真的模型，照存下的报告重放。"""
    from cerebel.evaluation import see as se
    from cerebel.evaluation import see_synth as ss
    kit, _, _ = batch.rig()
    scene = HELD.get("scene")
    if scene is None:
        from cerebel.envs.libero import LiberoGoalScene
        scene = LiberoGoalScene(pd.TASK)
    res = []
    for t in thirty():
        rec = st.load(BASE / sd.path(t))
        res.append((sd.path(t), ss.replay_differs(rec, se.replay(kit, rec, t, scene.state_spec, scene.control_spec))[0], ss.replay_differs(rec, se.replay(kit, rec, t, scene.state_spec, scene.control_spec, raw_rule=True))[1]))
    scene.close()
    return replay_item(res)


def replay_item(res):
    bad, turned = [f"{p} {w}" for p, w, _ in res if w], sum(n for *_, n in res)
    return "5. 真盘子换成乱码（历史里的也换），照存下的报告重放中间层：每一步的命令、收到的、规则乙、报的事逐位相同；反证：故意让规则乙读换以前的盘子，区域或者计数有变化", not bad and turned > 0 and len(res) == 30, f"{len(res)} 局 {bad[:3] or ''}；反证 {turned:,} 步有变化，{sum(n > 0 for *_, n in res)} 局"


def recount(extra=()):
    p = subprocess.run([sys.executable, str(ELSE), str(BASE), *extra], capture_output=True, text=True)
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def differ(R, other):
    """报表的数和另写的比：整数、真假、说法、精确分数完全一样，浮点数差不到 1e-9 → (不同的, 比了几个)。"""
    mine = {k: v for k, v in R.items() if k != "判"} | {"判": {k: v for k, v in R["判"].items() if k != "说"}}
    a, b = st.leaves(tame(mine)), st.leaves(tame(other))
    same = lambda x, y: abs(x - y) < 1e-9 if type(x) is float and type(y) is float else type(x) is type(y) and x == y
    return [k for k in sorted({*a, *b}) if k not in a or k not in b or not same(a[k], b[k])], len(b)


def golden_same():
    lack = [Path(g).name for g in GOLDENS if not Path(g).exists()]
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
    commits = {load_json(plan_of(b))["commit"] for b in sd.BATCHES}
    before, many = sealed()
    X, num = st.registered(), st.rules()
    bad, n, owed, rows, timed = audit(X, n_jobs)
    items = items_of(bad, n, owed)
    clock, told = clock_item(timed) if timed else (["10. 钟没有写快", False, "计时的没有"], {})
    never = [(x["cell"], x["episode"]) for x in X if x["batch"] == "main" and x["arm"] == st.TRUTH and x["cell"] != "slide" and st.never_again(st.load(x["old"])) is not None]
    other, err = recount()
    R = st.report(rows, num) if len(rows) == len(X) else None
    diff, compared = differ(R, other["数"]) if R and other else ([err or "没有跑齐"], 0)
    after, _ = sealed()
    gold, gold_say = golden_same()
    synth = load_json(BASE / "synth/report.json")
    listed = {x["path"] for x in X}
    there = {str(p.relative_to(BASE)) for b in sd.BATCHES for p in (BASE / b / "steps").glob("*.npz")}
    lone = [json.loads(v) for v in (BASE / "time/queue.jsonl").read_text().splitlines()]
    steps = f"{other['逐步']['局']:,} 局、{other['逐步']['步']:,} 步、{other['逐步']['张']:,} 张 {other['逐步']['不同'][:3] or ''}" if other else err
    items += [["2. 照旧记录另推：200～399 号的原位、开局就挪，P 一次都不会重新认", not never, f"400 局 {never[:3] or ''}"], [*redrawn()], [*replayed()],
              ["6. 另写的脚本逐步重算：每张的位置、状态、脚印、到手步，每步换进去的数、规则乙、报在第几步、为什么停，P 和 N 的门、认、三本账、喂的、实发的命令", other is not None and not other["逐步"]["不同"] and other["逐步"]["局"] == len(X), steps],
              ["6. 另写的脚本重算报表里的每一个数和五条判据（区间的端点是精确分数）", not diff and compared > 0, f"{compared:,} 个 {diff[:3] or ''}"], [*set_down()], clock,
              ["10. 晚于钟的几张，另写的脚本数的相同", other is not None and bool(timed) and other["晚于钟"] == told["晚于钟"], str(other and other["晚于钟"])],
              ["计时那一批单进程，开跑时显卡上除了系统的桌面程序，没有别的计算程序", all(q["jobs"] == 1 and all(any(d in x for d in DESKTOP) for x in q["card before"]) for q in lone), f"{len(lone)} 次跑完；开跑时有 {[x.split(', ', 1)[1] for q in lone for x in q['card before']] or '没有'}"],
              ["8、9. 合成检查：手算例，假批次，故意弄错的每一种都查得出", synth["passed"], f"{len(synth['items'])} 项全过，弄错 {synth['mutants']} 种"], ["没有多出来的文件；几批同一个提交，和合成检查的代码相同", there == listed and len(commits) == 1 and not before_run(next(iter(commits))), f"{len(there):,} 个文件；提交 {'、'.join(c[:7] for c in commits)} {before_run(next(iter(commits))) or ''}"],
              ["设计原文没有变", st.sha_of(st.design()) == st.SHA, f"{st.BYTES:,} 字节"], ["1. 旧记录照封存清单没有变，用以前、用完以后各核一遍；看图模型的权重也没有变", not before and not after and not weights() and many == 11107, f"{many:,} 个文件"], ["1. golden 10 组不变", gold, gold_say], ["输出不到 15 GB", room() < sd.FULL_DISK, f"{room() / 1e9:.2f} GB"]]
    passed = all(ok for _, ok, _ in items)
    print("\n".join(table(items)))
    if not passed:
        print("\n有问题的（前 12 条）：", *[f"- {a} {b} {c}" for a, b, c in bad[:12]], *([] if not diff else [f"- 数不同的 {len(diff)} 个：{diff[:12]}"]), "核对没有全过：停。没有写报表", sep="\n")
        return False
    out = BASE / "report"
    queue = [json.loads(v) for b in sd.BATCHES for v in (BASE / b / "queue.jsonl").read_text().splitlines()]
    batch.write_new({out / "report.json": dump({"R": R, "items": items, "clock": told, "commit": next(iter(commits)), "report commit": batch.head(), "predictions": st.predictions(R), "queue": queue}), out / "rows.json": dump([{k: v for k, v in r.items() if k not in ("miss", "hand", "slid")} for r in rows]), out / "report.md": page(R, items, told)})
    print(f"\n核对 {len(items)} 项全过。报表写在 {out}/")
    return True


# ======================================================================
# 报表的样子
# ======================================================================
def page(R, items, told):
    V, A, G, S = R["判"], R["各支"], R["半路没了"], R["三格看图"]
    f, yes = lambda v, k=2: "—" if v is None else f"{float(v):.{k}f}", lambda b: "过" if b else "**没过**"
    band = lambda c: f"{float(c['diff']):+.2f}（{float(c['lo']):+.2f}～{float(c['hi']):+.2f}）"
    dist = lambda d, k=1: f"{f(d.get('中位'), k)} / {f(d.get('95%'), k)}"
    C, num = R["五条"], st.rules()
    share = 100 * S["说对"] / S["报了"] if S["报了"] else 0
    L = ["# 照眼睛走（W）· 报表", "", "差都是百分点，同编号配对，按起点整簇重抽的 95% 区间；距离是毫米，水平的。", "", "## 五条判据", ""]
    L += hs.table(["判据", "线", "数", "结果"], [["一、放得成（看图 − 真值，三格）", f"下界 > {num.lines['一']:+.0f}", band(C["一"]), yes(V["一"])], ["二、滑开的时候，照眼睛更新有用（看图 − 补偿只算两次）", f"下界 > {num.lines['二']:+.0f}", band(C["二"]), yes(V["二"])],
                                                  ["三、自己说得准，也说得出", f"报了的至少 95% 说对；至少 480/600；看图 − 真值下界 > {num.lines['三']:+.0f}", f"{S['说对']}/{S['报了']}（{share:.1f}%），{yes(V['三 分'][0])}；{S['说对']}/{S['局']}，{yes(V['三 分'][1])}；{band(C['三'])}，{yes(V['三 分'][2])}", yes(V["三"])],
                                                  ["四、碰倒别的（看图 − 真值，末帧）", f"上界 < {num.lines['四']:+.0f}", band(C["四"]), yes(V["四"])], ["五、没了就停", "报“放好了”0 局；停对至少 38/40", f"{G['报放好了']} 局；{G['停对']}/{G['局']}", yes(V["五"])]])
    L += ["", f"照写死的：**{V['说']}**。", "", "## 每格每支", ""]
    L += hs.table(["格 · 支", "放成", "报了“放好了”", "说对", "放成了没报", "误停", "没拿起来", "碰倒别的"], [[k, f"{d['放成']}/{d['局']}", d["报了"], d["说对"], d["放成了没报"], len(d["误停"]), len(d["没拿起来"]), d["碰倒别的"]] for k, d in A.items()])
    L += ["", "没说对的，一局只归一类：", ""] + hs.table(["格 · 支", *st.WHY], [[k, *(d["没说对"][w] for w in st.WHY)] for k, d in A.items()])
    L += ["", "误停的逐局：" + ("；".join(f"{k} {'、'.join(f'{e:03d}' for e in d['误停'])}" for k, d in A.items() if d["误停"]) or "没有") + "。没拿起来的：" + ("；".join(f"{k} {'、'.join(f'{e:03d}' for e in d['没拿起来'])}" for k, d in A.items() if d["没拿起来"]) or "没有") + "。", "", "## 各对的差（只描述，没有校正）", ""]
    L += hs.table(["", "差（95% 区间）", "多几局", "少几局", "McNemar"], [[k, band(c), c["多"], c["少"], f(c["McNemar"], 3)] for k, c in {**{f"第{k}条": v for k, v in C.items()}, **R["别的差"]}.items()])
    L += ["", "## 报错的，逐局", ""] + (hs.table(["格", "支", "编号", "第几步报", "碗离真盘子", "哪一类"], [[st.SAY[c], st.SAY[w], f"{e:03d}", at, f(off, 1), why] for c, w, e, at, off, why in R["报错的"]]) if R["报错的"] else ["没有。"])
    L += ["", "## 什么时候报、停在哪", ""] + hs.table(["格 · 支", "谓词头一次成立（中位 / 95%）", "报在第几步", "从头一次成立到报", "碗最后离真盘子", "门关在第几步", "最后认的离那一刻的真盘子", "其中 10 毫米以内"], [[k, dist(d["谓词头一次成立"], 0), dist(d["报在第几步"], 0), dist(d["从头一次成立到报"], 0), dist(d["碗最后离真盘子"]), dist(d.get("门关在第几步", {}), 0), dist(d.get("最后认的离真盘子", {})), d.get("最后认的离真盘子", {}).get("10 毫米以内", "—")] for k, d in A.items()])
    E = {k: d for k, d in A.items() if "状态" in d}
    L += ["", "## 看图的：报的时候手上的数有多旧", ""] + hs.table(["格 · 支", "最新那份几步以前拍的（中位 / 95%）", "它和最近一次新鲜差几步", "最近一次新鲜几步以前", "新鲜", "相容", "多等过的局", "多等了几步"], [[k, *(dist(d["报的时候"][w], 0) for w in ("最新那份几步以前拍的", "它和最近一次新鲜差几步", "最近一次新鲜几步以前")), d["报的时候"]["新鲜"], d["报的时候"]["相容"], d["报的时候"]["多等过的局"], dist(d["报的时候"]["多等了几步"], 0)] for k, d in E.items()])
    L += ["", "## 看图的：看到的和真盘子差多少", ""] + hs.table(["格 · 支", "新鲜的，同一张的差（中位 / 95%）", "最大", "手上的，当时的差", "最大", "相容时盘子其实挪了", "最多", "其中 10 毫米以上（张）", "门比真值那支早 / 晚几局", "按名字重找 / 找到"], [[k, dist(d["新鲜的差"], 2), f(d["新鲜的差"].get("最大"), 1), dist(d["手上的差"], 2), f(d["手上的差"].get("最大"), 1), dist(d["相容时盘子挪了"], 2), f(d["相容时盘子挪了"].get("最大"), 1), d["相容时盘子挪了"]["10 毫米以上"], f"{d['门比真值那支']['早']} / {d['门比真值那支']['晚']}", " / ".join(map(str, d["按名字重找"]))] for k, d in E.items()])
    L += ["", "六种状态各几张：", ""] + hs.table(["格 · 支", *st.KIND], [[k, *(f"{v:,}（{100 * v / max(sum(d['状态'].values()), 1):.1f}%）" for v in d["状态"].values())] for k, d in E.items()])
    L += ["", "## 半路没了，逐局", "", f"停对 {G['停对']}/{G['局']}，报“放好了” {G['报放好了']} 局，没拿起来 {G['没拿起来']} 局。", ""] + hs.table(["编号", "第几步拿起来", "报的是什么", "第几步", "拿起来以后几步", "停满时两指都碰着碗", "张过爪", "停对"], [[f"{e:03d}", "—" if c is None else c, k, n, "—" if d is None else d, "是" if b else "否", "是" if o else "否", "是" if ok else "否"] for e, c, k, n, d, b, o, ok in G["逐局"]])
    N = R["一开始就没有"]
    L += ["", "## 一开始就没有，逐局", "", f"一步没动、报没看到盘子的 {N['没动、报没看到']}/{N['局']}。", ""] + hs.table(["编号", "报的是什么", "走了几步"], [[f"{e:03d}", k, n] for e, k, n in N["逐局"]])
    L += ["", "## 计时（单进程 10 局，毫秒，含脚印那一段）", ""] + hs.table(["", "张", "中位", "95%", "最慢"], [[k, *(["没有考到", "", "", ""] if isinstance(v, str) else [v["个"], f(v.get("中位"), 1), f(v.get("95%"), 1), f(v.get("最大"), 1)])] for k, v in told.items() if k != "晚于钟"])
    P = st.predictions(R)
    L += ["", f"赶不上写死的到手步的 {told['晚于钟'][0]} / {told['晚于钟'][1]:,} 张。", "", "## 预测", "", f"成立 {sum(p[4] for p in P)}/{len(P)}：Claude {sum(p[4] for p in P if p[0] == 'Claude')}/7，Astra {sum(p[4] for p in P if p[0] == 'Astra')}/7。", ""] + hs.table(["谁", "第几条", "说的", "实际", "成立"], [[a, b, c, d, "是" if e else "否"] for a, b, c, d, e in P])
    return "\n".join(L + ["", "## 核对", ""] + table(items)) + "\n"


# ======================================================================
# 图：照登记写死的挑
# ======================================================================
def chosen(rows):
    """→ [(哪一局, 第几步, 说的是什么；没有的那张第几步是 None)]。"""
    at = {(r["batch"], r["cell"], r["arm"], r["episode"]): r for r in rows}
    out = []
    for c in st.CELLS:
        r = at["main", c, "see", 200]
        out += [(r, r["changed"], "拿起来那一步"), (r, r["steps"] if r["event"] == st.PLACED else None, "报“放好了”那一步")]
    wrong = [r for c in st.CELLS for r in rows if (r["batch"], r["cell"], r["arm"]) == ("main", c, "see") and r["event"] == st.PLACED and not r["right"]]
    out += [(r, r["steps"], f"报错的（{r['wrong']}），报的那一步") for r in wrong[:2]] or [(None, None, "报错的")]
    r = at["gone", "here", "see", 200]
    return out + [(r, r["steps"] if r["event"] == st.VANISHED else None, "半路没了，停住那一步")]


def figs(n_jobs=14):
    from PIL import Image, ImageDraw, ImageFont

    from cerebel.evaluation import plate as pl
    from cerebel.perception.place import Lens
    from cerebel.perception.still import GRID, Footprint, shrink
    out = BASE / "report/figs"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    X = [x for x in st.registered() if x["arm"] == st.SEE and x["batch"] in ("main", "gone")]
    rows = audit(X, n_jobs)[3]
    out.mkdir(parents=True)
    font = next((ImageFont.truetype(f, 18) for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc") if Path(f).exists()), None) or ImageFont.load_default()
    edge, stage, told = lambda m: m & ~shrink(m), pl.Stage(), []
    for i, (r, n, why) in enumerate(chosen(rows)):
        if n is None:
            told.append([None, f"{'' if r is None else st.SAY[r['cell']] + ' ' + format(r['episode'], '03d') + ' '}{why}：没有"])
            continue
        path = str(BASE / f"{r['batch']}/steps/{r['cell']}_see_ep{r['episode']:03d}.npz")
        rec, whole = st.load(path), BASE / r["batch"] / "full" / Path(path).name
        stage.open({"cell": "here", "source": path})
        im = np.array(np.load(whole)["rgb"][n] if whole.exists() else stage.shoot(n)["rgb"])
        k, of = int(rec["hand_k"][n]), int(rec["hand_of"][n])
        lens = Lens(rec["cam_pos"], rec["cam_mat"], float(rec["cam_fovy"]), pd.SIZE)
        cut = np.r_[0, np.cumsum(rec["eye_inside_n"])]

        def ring(m):
            return np.unpackbits(rec["eye_ring"][m]).reshape(pd.SIZE, pd.SIZE).astype(bool)

        def pixel(p):
            """世界里的点 → (列, 行)。"""
            d = (np.asarray(p) - lens.pos) @ lens.mat
            return pd.SIZE / 2 - lens.focal * d[..., 0] / d[..., 2] - 0.5, pd.SIZE / 2 + lens.focal * d[..., 1] / d[..., 2] - 0.5
        base, depth = ring(of), np.zeros((pd.SIZE, pd.SIZE), np.float32)
        depth[base] = rec["eye_inside"][cut[of]:cut[of + 1]]
        print_ = Footprint(lens.points(shrink(base), depth))
        cells = (np.argwhere(edge(print_.map)) + print_.low + 0.5) * GRID
        height = float(rec["eye_pos"][of][2])                       # 脚印画在那一次看到的高度上
        im[edge(np.unpackbits(rec["eye_truth"][n]).reshape(pd.SIZE, pd.SIZE).astype(bool))] = (0, 220, 0)
        im[edge(ring(k))] = (255, 0, 255)
        c, v = (np.clip(np.round(a).astype(int), 0, pd.SIZE - 1) for a in pixel(np.c_[cells, np.full(len(cells), height)]))
        im[v, c] = (0, 200, 255)
        big = Image.fromarray(im).resize((1024, 1024), Image.NEAREST)
        draw = ImageDraw.Draw(big)
        x, y = (2 * float(a) + 1 for a in pixel(np.r_[rec["hand_plate"][n][:2], height]))
        draw.line((x - 12, y, x + 12, y), fill="yellow", width=3)
        draw.line((x, y - 12, x, y + 12), fill="yellow", width=3)
        sheet = Image.new("RGB", (1024, 1024 + 90), "white")
        sheet.paste(big, (0, 90))
        gap = 1000 * float(np.hypot(*(rec["hand_plate"][n] - rec["state_obj_pos"][n, 3])[:2]))
        say = f"{st.SAY[r['cell']]}{'·半路没了' if r['batch'] == 'gone' else ''} {r['episode']:03d} 第 {n} 步（{why}）：手上最新的是第 {k} 张（{st.KIND[rec['hand_kind'][n]]}），盘子的位置是第 {of} 张量的" + (f"，离这一刻的真盘子 {gap:.1f} 毫米" if gap < 300 else "，盘子已经不在")
        ImageDraw.Draw(sheet).text((8, 4), say + f"\n画面是走完第 {n} 步的真场景{'' if whole.exists() else '（从镜像重画）'}；绿 = 这一刻看得见的真轮廓\n紫 = 第 {k} 张看到的圈，青 = 第 {of} 张的脚印，黄十字 = 手上的盘子位置；都是这一步已经到手的", fill="black", font=font)
        name = f"{i + 1}_{r['batch']}_{r['cell']}_ep{r['episode']:03d}_n{n:03d}.png"
        sheet.save(out / name)
        told.append([name, say])
    stage.close()
    (out / "list.json").write_text(dump(told))
    print(*[f"{a or '（没有图）'}：{b}" for a, b in told], sep="\n")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=sd.OUT)
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("what", choices=["spot", "synth", "run", "gate", "verify", "figs", "worker"])
    p.add_argument("rest", nargs="*")
    a = p.parse_args()
    BASE = Path(a.out)
    if a.what == "synth":
        from cerebel.evaluation import see_synth
        ok = see_synth.main(BASE / "synth", sys.modules["__main__"])
    elif a.what == "worker":
        worker(a.rest[0], a.rest[1], int(a.rest[2]), int(a.rest[3]))
        ok = True
    elif a.what == "run":
        ok = run(a.rest[0], a.jobs)
    elif a.what == "gate":
        ok = {"check": gate_check, "first": gate_first}[a.rest[0]](a.jobs or 14)
    else:
        ok = spot() if a.what == "spot" else {"verify": verify, "figs": figs}[a.what](a.jobs or 14)
    sys.exit(0 if ok else 1)
