"""看图认盘子（V）的运行入口。设计、判据、登记见 docs/gen2/plate.md，跑批用的数在 evaluation/plate_design.py；核对那边的清单、门槛从设计原文和登记里读（plate_stats.py）。

    python scripts/gen2_plate.py fetch         # 下三份权重（只要 safetensors、配置、词表；不带身份信息），核校验值；以后都断网跑
    python scripts/gen2_plate.py synth         # 合成检查：假眼睛，手算例；假批次从头走完报表，再故意弄错，每一种都要查得出
    python scripts/gen2_plate.py check         # 设计第 8 节第 1、2、3、6 条：先摆一遍、当场拍、换算、P 的规矩；有一条不过就停
    python scripts/gen2_plate.py run dev       # 开发 220 份
    python scripts/gen2_plate.py pick          # 照登记 h 从开发里定用哪一个认名字的；只印结论，改 plate_design.FINDER 要另外提交
    python scripts/gen2_plate.py run name      # 正式：名字档 359 局，单进程，计时
    python scripts/gen2_plate.py run true|none|gone|peek      # 圈好档、没有盘子、拿走又放回、没有偷看那 6 局
    python scripts/gen2_plate.py twins         # 修订那一条：放行的那 8 帧各把两种样子重画出来，存 twins/
    python scripts/gen2_plate.py verify        # 从头核，出三条判据和全部报表 → report/
    python scripts/gen2_plate.py figs          # 照登记写死的次序挑 8 张图 → report/figs/
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_plate/<哪一次>，动手以前和每次提交以后各录一次；verify 会核）

输出在 runs/gen2_plate/（--out 换目录），不覆盖已有的，不往旧目录里写；旧记录只读，用以前、用完以后各照封存清单核一遍。中断了用同一条命令续跑：先把已有的逐个读一遍，坏的挪开留着。核对全过以前不露判据的数。
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import plate_stats as pt
from cerebel.evaluation.batch import load_json
from cerebel.perception.look import FILES, WEIGHTS

BASE = Path(pd.OUT)
GOLDEN, GOLDENS = "runs/refactor_golden/ref", [f"runs/refactor_golden/gen2_plate/{x}" for x in ("before", "registered", "code", "finder", "amended", "amended_code")]
AFRESH = "synth_b"                                                  # 修订以后重做的合成检查；原来的 synth/ 不动
CHECKERS = ("scripts/gen2_plate.py", "src/cerebel/evaluation/plate_stats.py", "src/cerebel/evaluation/plate_synth.py", "tests/test_plate.py")      # 数据跑完以后只许改这四个，名字写死
RETOLD = {"twins", "let_through", "apart", "proof"}                 # plate_stats.py 里改过的、新加的函数，只有这几个
ELSE = Path(__file__).with_name("gen2_plate_recount.py")
dump = lambda x: json.dumps(tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def tame(x):
    """能写进 JSON 的样子：数组变列表，空值变 null。"""
    if isinstance(x, dict):
        return {str(k): tame(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tame(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def digest_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else "没有"


def sealed():
    """旧记录照两份封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
    bad, many = [], 0
    with Pool(8) as pool:
        for path, (n, own) in pd.SEALS.items():
            want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
            wrong, many = sum(a != b for a, b in zip(pool.map(digest_of, want, chunksize=64), want.values())), many + len(want)
            bad += [f"{path}：{x}" for x, no in (("清单自己变了", own != digest_of(path)), (f"有 {len(want)} 个，应为 {n}", len(want) != n), (f"变了或者没有的 {wrong} 个", wrong)) if no]
    return bad, many


def weights():
    """本机缓存里的三份权重，逐个文件重算校验值 → 问题。"""
    from huggingface_hub import snapshot_download
    bad = []
    for k, (repo, version) in WEIGHTS.items():
        want = pd.WEIGHTS[k][1]
        bad += [] if pd.WEIGHTS[k][0] == version else [f"{k} 的版本两处写得不同"]
        try:
            d = Path(snapshot_download(repo, revision=version, allow_patterns=list(FILES), token=False, local_files_only=True))
        except Exception as e:
            bad.append(f"{k} 没有下好：{type(e).__name__}")
            continue
        bad += [f"{k}/{f} 不对" for f, s in want.items() if digest_of(d / f) != s]
    return bad


def fetch():
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download
    for repo, version in WEIGHTS.values():
        snapshot_download(repo, revision=version, allow_patterns=list(FILES), token=False)
    bad = weights()
    print("三份权重" + ("都在，校验值和登记的相同" if not bad else f"不对：{bad}"))
    return not bad


def but_finder(commit, now="HEAD"):
    """从 commit 到现在，src 和 scripts 除了 FINDER 那一个常数，一行没变。"""
    diff = subprocess.run(["git", "diff", "-U0", commit, now, "--", "src", "scripts"], capture_output=True, text=True, check=True).stdout.splitlines()
    lines = [x for x in diff if x[:1] in "+-" and not x.startswith(("+++", "---"))]
    return all(re.match(r'^[+-]FINDER = (None|"gdino"|"owl")\s', x) for x in lines) and len(lines) in (0, 2)


def pieces(text):
    """源码里最外一层的每一样 → {名字或者那一句: 原文}。"""
    import ast
    return {getattr(k, "name", None) or ast.unparse(k): ast.get_source_segment(text, k) for k in ast.parse(text).body}


def code_since(data):
    """跑批那个提交以后改了什么：只有核对用的那四个文件；plate_stats.py 里除了比两份的，别的一字没变；重做的合成检查就是现在的代码 → (对不对, 说明)。"""
    names = subprocess.run(["git", "diff", "--name-only", data, "HEAD", "--", "src", "scripts", "tests"], capture_output=True, text=True, check=True).stdout.split()
    p = CHECKERS[1]
    a, b = pieces(subprocess.run(["git", "show", f"{data}:{p}"], capture_output=True, text=True, check=True).stdout), pieces(Path(p).read_text())
    moved = {k for k in {*a, *b} if a.get(k) != b.get(k)}
    r = load_json(BASE / AFRESH / "report.json")
    return set(names) <= set(CHECKERS) and moved == RETOLD and r["passed"] and batch.same_code(r["commit"]), f"{data[:7]} 以后改了 {'、'.join(names)}；plate_stats.py 里动过的只有 {'、'.join(sorted(moved))}；{AFRESH} 在 {r['commit'][:7]}"


def needs(*what):
    """前面几步过了没有，过了以后代码变没变。"""
    for w, p, say in (("synth", BASE / "synth/report.json", "合成检查"), ("check", BASE / "check/report.json", "核对第 1、2、3、6 条")):
        if w in what:
            if not p.exists() or not load_json(p)["passed"]:
                raise SystemExit(f"{say}还没有过，不能往下")
            if not but_finder(load_json(p)["commit"]):
                raise SystemExit(f"{say}之后改过代码：先重做")


def room():
    """输出一共占多少。"""
    return sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file())


# ======================================================================
# 跑
# ======================================================================
def plan_of(part):
    return BASE / pd.DIR[part] / f"plan_{part}.json"


def sound(jobs, out):
    """接着跑以前，已有的逐个读一遍；读不出来的挪开留着 → 挪开的。"""
    broken = []
    for t in jobs:
        p = out / t["file"]
        if p.exists():
            try:
                pt.load(p)
            except Exception:
                q = p.with_name(p.name + f".broken{int(time.time())}")
                p.rename(q)
                broken.append(str(q))
    return broken


DESKTOP = ("gnome-remote-desktop", "gnome-shell", "Xorg", "Xwayland")      # 系统自己的桌面程序，不是我们开的，停不了；别的一个都不许有


def on_card():
    """显卡上现在有哪些计算程序：只记进程号、名字、占多少。"""
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [x.strip() for x in r.splitlines()]


def run(part, n_jobs):
    batch.need_clean()
    needs("synth", "check")
    if part != "dev":
        if pd.FINDER is None:
            raise SystemExit("认名字的还没有定：先跑开发、pick，再把 plate_design.FINDER 单独提交一次")
        p = plan_of("dev")
        if not p.exists() or batch.missing(BASE / "dev", load_json(p)["tasks"]):
            raise SystemExit("开发还没有跑完")
        for other in ("name", "true", "none", "gone"):
            if plan_of(other).exists() and load_json(plan_of(other))["commit"] != batch.head():
                raise SystemExit(f"正式的几批要在同一个提交上跑：现在的提交和 {other} 的不同")
    if part in ("true", "none", "gone", "peek") and (not plan_of("name").exists() or batch.missing(BASE / "main", load_json(plan_of("name"))["tasks"])):
        raise SystemExit("先跑名字档：别的都排在它后面")
    bad, n = sealed()
    print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    wrong = weights()
    if bad or wrong:
        raise SystemExit(f"旧记录变了，或者权重不对：{wrong}")
    if room() > pd.FULL_DISK:
        raise SystemExit("输出超过 20 GB：停")
    out, jobs, n_jobs = BASE / pd.DIR[part], pd.tasks(part), min(n_jobs, pd.MOST_JOBS.get(part, pd.JOBS))
    plan = {"part": part, "commit": batch.head(), "design_sha256": pd.DESIGN_SHA256, "finder": None if part == "dev" else pd.FINDER, "weights": {k: v[0] for k, v in pd.WEIGHTS.items()}, "tasks": jobs}
    p = plan_of(part)
    if p.exists():
        if load_json(p) != json.loads(json.dumps(plan)):
            raise SystemExit(f"{p} 与这次的提交或清单不同：不能接着跑，也不覆盖")
        broken = sound(jobs, out)
        print(f"接着跑：已有的读了一遍，坏的挪开了 {len(broken)} 个 {broken}", flush=True)
    else:
        batch.write_new({p: json.dumps(plan, ensure_ascii=False, indent=1)})
        broken = []
    todo, t0, card = len(batch.missing(out, jobs)), time.time(), on_card()
    print(f"{part}：{len(jobs)} 份，还差 {todo} 份；提交 {plan['commit'][:7]}；{min(n_jobs, max(todo, 1))} 个进程", flush=True)
    procs = []
    for i in range(min(n_jobs, todo)):
        with open(out / f"worker_{part}{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--out", str(BASE), "worker", part, str(i), str(min(n_jobs, todo))], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in procs]
    left = len(batch.missing(out, jobs))
    with open(out / f"queue_{part}.jsonl", "a") as f:
        f.write(json.dumps({"wall": round(time.time() - t0, 1), "jobs": n_jobs, "ran": todo - left, "left": left, "codes": codes, "commit": plan["commit"], "card before": card, "broken": broken, "bytes": room()}) + "\n")
    print(f"{part}：{time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 份；输出一共 {room() / 1e9:.2f} GB", flush=True)
    return not left and not any(codes) and room() <= pd.FULL_DISK


def worker(part, i, n):
    from cerebel.evaluation import plate as pl
    out, plan = BASE / pd.DIR[part], load_json(plan_of(part))
    todo = [t for t in plan["tasks"][i::n] if not (out / t["file"]).exists()]
    who = {"git_commit": batch.head(), "git_dirty": bool(batch.git("status", "--porcelain", "--untracked-files=no")), "weights": plan["weights"], "names": list(pd.NAMES), "target": pd.TARGET}
    stage = pl.Stage()
    for finder in sorted({t["finder"] or "" for t in todo}):
        with open(out / f"eye_{part}{i}.log", "a") as log:
            link = pl.Link(finder or None, log)
            for t in [t for t in todo if (t["finder"] or "") == finder]:
                t0 = time.time()
                arrays, told, whole = pl.watch(stage, link, t)
                if room() > pd.FULL_DISK:
                    raise SystemExit("输出超过 20 GB：停")
                if whole is not None and not (out / "full" / Path(t["file"]).name).exists():
                    batch.save_once(out / "full" / Path(t["file"]).name, whole, i)
                batch.save_once(out / t["file"], {**arrays, "meta": np.array(json.dumps({**who, **t, **told, "seconds": round(time.time() - t0, 2)}, ensure_ascii=False))}, i)
                print(t["file"], flush=True)                        # 核对之前不看数
            link.close()
    stage.close()


# ======================================================================
# 设计第 8 节第 1、2、3、6 条：开发以前
# ======================================================================
HELD = {}


def set_stage():
    from cerebel.evaluation import plate as pl
    HELD["stage"] = pl.Stage()


def swept(job):
    """第 1 条：清单里的一局先摆一遍，只比不画 → (几帧, 问题)。"""
    cell, e = job
    stage, t = HELD["stage"], {"cell": cell, "source": pd.source(cell, e), "plate": pd.source(pd.MOVED, e) if cell == pd.GONE else None}
    stage.open(t)
    old, back = pt.load(pt.source(cell, e)), pt.load(pt.source("moved", e))["flat"][0][31:38] if cell == "gone" else None
    flat, things = map(np.array, zip(*(stage.put(n) for n in range(len(stage.flat)))))
    pos, quat = stage.placed()
    rec = {"flat": flat, "things": things, "plate": things[:, pt.PLATE], "fixture_pos": pos, "fixture_quat": quat, "n": np.arange(len(flat))}
    return len(flat), [f"{cell} {e:03d} {w}" for w in pt.put_back(rec, old, cell, back, pt.rules())]


def p_one(path):
    old = pt.load(path)
    return None if old["meta"]["walk"]["changed"] is None else [f"{path} {w}" for w in pt.p_rule(old)[0]]


def p_rules():
    """第 6 条：有旧记录可比的，喂当年的真值，认的位置、门逐位相同 → (问题, 几局, 没有换目标的几局)。"""
    files = [pt.source("slide", e) for e in range(400)] + [f"runs/gen2_again/still/steps/here_again_i09_ep{e:03d}.npz" for e in range(100)]
    with Pool(8) as pool:
        got = pool.map(p_one, files, chunksize=8)
    return [b for g in got if g for b in g], sum(g is not None for g in got), sum(g is None for g in got)


def conversions(stage):
    """第 3 条：开发的 40 份第一帧、40 帧拿着走的；每一样都另拿弄错的试一遍，要抓得出来 → [(项, 过没有, 说明)]。"""
    from cerebel.evaluation import plate as pl
    from cerebel.perception import place
    num, n = pt.rules(), Counter()
    off, side, tall, same, plain, bad, seen, wrong = [], [], [], 0, 0, [], set(), Counter()
    half = {"上下": [], "左右": []}
    ray = lambda lens: lambda c, row, col: lens.rays(row, col)
    for lay, lines in (("first", [(c, e, 0) for c in (pd.HERE, pd.MOVED) for e in pd.DEV]), ("carry", [(c, e, k) for c in pd.CARRY[0] for e in pd.CARRY[1] for k in pd.CARRY[2]])):
        for c, e, k in lines:
            stage.open({"cell": c, "source": pd.source(c, e)})
            at = 0 if lay == "first" else stage.meta["walk"]["changed"] + k
            s = stage.shoot(at)
            plate, outline, cam = s["things"][pt.PLATE], s["who"] == pl.PLATE, (*stage.cam.pose(), pd.SIZE)
            lens = place.Lens(*cam)
            ids_depth = stage.cam.metres(stage.cam.draw(ids=True)[1])
            low, high, out = pt.heights(s["depth"], outline, plate, cam, num)
            tall.append((low, high, out, lay))
            same += np.array_equal(ids_depth[outline], s["depth"][outline])
            wrong[f"深度画了 site {lay}"] += pt.heights(stage.cam.metres(stage.cam.draw(ids=True, sites=True)[1]), outline, plate, cam, num)[2] > 0
            n[lay] += 1
            if lay == "carry":
                continue
            seen.add((pl.digest(s["rgb"]), pl.digest(s["depth"])))
            plain += np.array_equal(s["rgb"], stage.scene.render(pd.CAMERA, pd.SIZE))
            for way in (pt.straight, ray(lens)):                    # 另写的射线、眼睛用的那份，各算一遍
                b, d = pt.table_off(s["depth"], s["who"], cam, stage.table(), num, way)
                bad += [f"{c} {e:03d} {w}" for w in b]
                off += d
            side.append(pt.side_off(place.gauge(outline, s["depth"], lens)[0], plate, cam))
            class Low(place.Lens):                                  # 少半行、少半列：弄错的换算
                def rays(self, row, col):
                    return super().rays(np.asarray(row, float) - 0.5, col)

            class Left(place.Lens):
                def rays(self, row, col):
                    return super().rays(row, np.asarray(col, float) - 0.5)
            half["上下"].append(bool(pt.table_off(s["depth"], s["who"], cam, stage.table(), num, ray(Low(*cam)))[0]))
            half["左右"].append(pt.side_off(place.gauge(outline, s["depth"], Left(*cam))[0], plate, cam))
            wrong["没翻正"] += bool(pt.table_off(s["depth"][::-1], s["who"][::-1], cam, stage.table(), num)[0])
            wrong["没换成米"] += bool(pt.table_off(stage.cam.draw(ids=False)[1], s["who"], cam, stage.table(), num)[0])
            wrong["彩色没翻正"] += not np.array_equal(s["rgb"][::-1], stage.scene.render(pd.CAMERA, pd.SIZE))
    mean, left = float(np.mean(side)), float(np.mean(half["左右"]))
    carry = [t for t in tall if t[3] == "carry"]
    caught = {"上下少半行（桌面）": sum(half["上下"]) == 40, "左右少半列（左右平均）": not abs(left) < num.side, "图没翻正（桌面）": wrong["没翻正"] == 40, "彩色没翻正（和 scene.render 比）": wrong["彩色没翻正"] == 40, "深度没换成米（桌面）": wrong["没换成米"] == 40, "深度画了 site（高度）": wrong["深度画了 site carry"] > 0}
    return [("3. 彩色和 scene.render 逐像素相同；第一帧 40 份都不同", plain == 40 and len(seen) == 40, f"{plain} 份相同，{len(seen)} 份不同"),
            ("3. 桌面 8 个像素：最前面的是桌子，深度和射线交桌面算出来的差不到 0.2 毫米；另写的射线、眼睛用的换算各算一遍", not bad and len(off) == 40 * 8 * 2, f"{len(off)} 个，最多差 {max(map(abs, off)):.4f} 毫米 {bad[:3] or ''}"),
            ("3. 左右：真轮廓走同一套换算以后减真盘子，40 份带正负号的平均，绝对值不到 0.4 毫米", len(side) == 40 and abs(mean) < num.side, f"平均 {mean:+.3f} 毫米，各份 {min(side):+.3f}～{max(side):+.3f}"),
            ("3. 高度：真轮廓里每个像素离盘子原点 −1～+18 毫米，80 帧；盘子里两种画法的深度逐像素相同", len(tall) == 80 and not any(t[2] for t in tall) and all(np.isfinite(t[0]) for t in tall) and same == 80, f"{min(t[0] for t in tall):.2f}～{max(t[1] for t in tall):.2f} 毫米，出界的 {sum(t[2] > 0 for t in tall)} 帧，两种画法相同的 {same} 帧"),
            ("3. 反证：拿弄错的再算一遍，每一种都抓得出来", all(caught.values()), "；".join(f"{k} {'抓得出' if v else '**抓不出**'}" for k, v in caught.items()) + f"。少半列平均 {left:+.3f} 毫米；画了 site 的 {len(carry)} 帧拿着走的里 {wrong['深度画了 site carry']} 帧出界")]


def lives():
    """第 2 条的真跑：每局整跑一遍，另停三次；存 live/。"""
    from cerebel.evaluation import plate as pl
    out, todo = BASE / "live", [t for t in pd.tasks("live") if not (BASE / pd.path(t)).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    stage = pl.Stage(substeps=True)
    for t in todo:
        arrays, told = pl.live(stage, kit, specs, t)
        batch.save_once(out / t["file"], {**arrays, "meta": np.array(json.dumps(info | t | told, ensure_ascii=False))}, 0)
        print(t["file"], flush=True)
    stage.close()


def scenes_same(stage):
    """第 2 条：真跑的每一步和旧记录逐位相同；停住当场拍的和重画的比。"""
    from cerebel.evaluation import plate as pl
    whole, bad, n, moving = [], [], Counter(), []
    for t in pd.tasks("live"):
        got, old = pt.load(BASE / pd.path(t)), pt.load(pt.source(t["cell"], t["episode"]))
        m = got["meta"]
        bad += [] if m["same_task"] and m["git_commit"] == batch.head() and not m["git_dirty"] else [f"{t['file']} 不是当年那一局，或者不是这个提交跑的"]
        if t["stop"] is None:
            n["整跑"] += 1
            n["步"] += len(got["flat"])
            whole += [] if np.array_equal(got["flat"], old["flat"]) else [f"{t['file']} 有一步和旧记录不同"]
            continue
        k = old["meta"]["walk"]["changed"] + t["stop"]
        stage.open(t)
        shots = []
        for i in (k, k - 1, k + 1):
            s = stage.shoot(i)
            shots.append((s["rgb"], s["depth"], np.packbits(s["who"] == pl.PLATE)))
        bad += [f"{t['file']} {w}" for w in pt.same_shot(got, old, k, *shots)] + ([] if m["stop_at"] == k else [f"{t['file']} 停错了步"])
        bad += [] if np.array_equal(got["plate"], old["flat"][k, 31:34]) else [f"{t['file']} 真盘子"]
        n["停住"] += 1
        hand, plate = 1000 * (old["state_eef_pos"][k - 1, 2] - old["state_eef_pos"][k, 2]), 1000 * float(np.hypot(*(old["flat"][k, 31:33] - old["flat"][k - 1, 31:33])))
        moving.append((t["cell"], t["stop"], hand, plate))
    down, slid = [h for _, s, h, _ in moving if s == -20], [p for c, s, _, p in moving if (c, s) == ("slide", 5)]
    return [("2. 当年的程序真跑：每一步的整份状态和旧记录逐位相同", n["整跑"] == 6 and not whole, f"{n['整跑']} 局、{n['步']} 步 {whole[:3] or ''}"),
            ("2. 真跑到选好的步就停，当场拍：深度、轮廓和重画的逐像素相同，彩色最多差 1；和错开一步的分得开", n["停住"] == 18 and not bad, f"{n['停住']} 张 {bad[:4] or ''}"),
            ("2. 停的步里有手在动的、盘子在滑的", len(down) == 6 and min(down) > 5 and len(slid) == 2 and min(slid) > 4, f"第 c − 20 步手往下 {min(down):.1f}～{max(down):.1f} 毫米一步；slide 第 c + 5 步盘子滑 {min(slid):.1f}～{max(slid):.1f} 毫米一步")]


def check(n_jobs):
    """有一条不过就停；每一条都核完再一起看。"""
    from multiprocessing import get_context

    from cerebel.evaluation import plate as pl
    batch.need_clean()
    needs("synth")
    out = BASE / "check/report.json"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    t0, (sealed_bad, many) = time.time(), sealed()
    bad, n, no = p_rules()
    items = [("旧记录照封存清单没有变（用以前）", not sealed_bad and many == 11107, f"{many:,} 个文件 {sealed_bad or ''}"), ("权重的版本、校验值", not (w := weights()), f"{sum(len(v[1]) for v in pd.WEIGHTS.values())} 个文件 {w or ''}"),
             ("6. P 的规矩：喂当年的真值，认的位置、门开没开逐位相同", not bad and (n, no) == (499, 1), f"{n} 局，{no} 局当年没有换目标 {bad[:3] or ''}")]
    with get_context("spawn").Pool(n_jobs, set_stage) as pool:
        got = pool.map(swept, pd.scenes(), chunksize=4)
    bad = [b for _, g in got for b in g]
    items.append(("1. 先摆一遍：设施、整份状态和旧记录逐位相同（拿走、放回的照单子另推），刷新以后四样东西的世界位置等于自己那几个关节值", not bad and (len(got), sum(k for k, _ in got)) == (519, 51546), f"{len(got)} 局、{sum(k for k, _ in got):,} 帧 {bad[:3] or ''}"))
    print(f"第 1、6 条核完，{time.time() - t0:.0f} 秒", flush=True)
    stage = pl.Stage()
    items += conversions(stage)
    lives()
    items += scenes_same(stage)
    stage.close()
    sealed_bad, many = sealed()
    items.append(("旧记录照封存清单没有变（用以后）", not sealed_bad and many == 11107, f"{many:,} 个文件 {sealed_bad or ''}"))
    passed = all(ok for _, ok, _ in items)
    batch.write_new({out: dump({"passed": passed, "commit": batch.head(), "seconds": round(time.time() - t0), "items": [[a, bool(b), c] for a, b, c in items]})})
    print("\n".join(hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", c] for a, ok, c in items])), f"\n核对第 1、2、3、6 条{'全过' if passed else '没有全过：停'}", sep="\n")
    return passed


# ======================================================================
# 从头核
# ======================================================================
RULES = (("齐全", "9. 齐全：照登记的清单，每个文件都在；编号、旧记录、提交、模型、权重的版本"), ("摆回去", "1. 画的时候每一帧再核：设施、整份状态、四样东西的世界位置、真盘子"), ("送过什么", "5. 真值没漏：送给眼睛的只有图、深度、标定、名字，真轮廓只有圈好档第 0 帧一次；它的进程里没有不该有的模块"),
         ("整张图", "存了整张图的那几局：摘要、圈里的深度、真轮廓和逐帧记的相同"), ("同一批图", "5. 圈好档重画的和名字档逐帧逐位相同：深度的摘要，真轮廓，真盘子（彩色照修订另核，见下一条）"), ("没有偷看", "4. 没有偷看：从选好的那一帧起换成乱码，前面的一个数不变（耗时不算）"))


def check_one(plans, x):
    """一份：照清单核到底，再数成一行。遇到不过的接着核。"""
    num, n, owed, bad = pt.rules(), Counter(), Counter(), []
    old, p, name = pt.load(x["source"]), BASE / x["path"], x["path"]
    T, twin, whole = len(old["flat"]), x["part"] == "true", x["part"] != "dev" and x["tier"] == "name" and x["episode"] in ({"gone": range(60, 64)}.get(x["cell"], range(10, 14)))
    owed.update({"齐全 份": 1, "摆回去 帧": T, "送过什么 份": 1, "整张图 帧": T * whole, "同一批图 帧": T * twin})
    if not p.exists():
        return {"n": n, "owed": owed, "bad": [("齐全", name, "没有")], "row": None}
    rec = pt.load(p)
    back = pt.load(pt.source("moved", x["episode"]))["flat"][0][31:38] if x["cell"] == "gone" else None
    for rule, got, many in (("齐全 份", pt.sourced(rec, x, plans[x["part"]], num), 1), ("摆回去 帧", pt.put_back(rec, old, x["cell"], back, num), len(rec["n"])), ("送过什么 份", pt.told_right(rec, x), 1)):
        bad += [(rule.split()[0], name, w) for w in got]
        n[rule] += many
    if whole:
        f = pt.load(p.parent.parent / "full" / p.name)
        ring = pt.rings(rec, "ring", np.arange(len(rec["n"])))
        from cerebel.evaluation.plate import digest
        bad += [("整张图", name, w) for w, ok in (("彩色的摘要", [digest(a) for a in f["rgb"]] == rec["rgb_sha"].tolist()), ("深度的摘要", [digest(a) for a in f["depth"]] == rec["depth_sha"].tolist()), ("圈里的深度", np.array_equal(np.concatenate([d[m] for d, m in zip(f["depth"], ring)]), rec["inside"])), ("真轮廓", np.array_equal(f["truth"], rec["truth"]))) if not ok]
        n["整张图 帧"] += len(f["rgb"])
    if twin:
        other = BASE / name.replace("_true_", "_name_")
        got = pt.twins(rec, pt.load(other)) if other.exists() else ["名字档那一份没有"]
        bad += [("同一批图", name, w) for w in got]
        n["同一批图 帧"] += len(rec["n"])
    return {"n": n, "owed": owed, "bad": bad, "row": pt.brief(rec, x, old, num) | ({"apart": pt.apart(pt.load(other), rec)} if twin and other.exists() else {})}


def audit(X, n_jobs):
    """一批清单从头核 → (问题, 核了多少, 应核多少, 各行)。"""
    plans = {p: load_json(plan_of(p)) for p in {x["part"] for x in X}}
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_one, plans), X, chunksize=2)
    return [b for r in res for b in r["bad"]], sum((r["n"] for r in res), Counter()), sum((r["owed"] for r in res), Counter()), [r["row"] for r in res if r["row"]]


def recount(extra=()):
    """另写的脚本从存下的原始东西重算 → (结果或者 None, 出了什么错)。"""
    p = subprocess.run([sys.executable, str(ELSE), str(BASE), *extra], capture_output=True, text=True)
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def differ(R, other):
    """报表的数和另写的比：整数、真假、说法完全一样，浮点数差不到 1e-9 → (不同的, 比了几个)。"""
    a, b = pt.leaves(tame({k: v for k, v in R.items() if k != "判"} | {"判": {k: v for k, v in R["判"].items() if k != "说"}})), pt.leaves(tame(other))
    same = lambda x, y: abs(x - y) < 1e-9 if type(x) is float and type(y) is float else type(x) is type(y) and x == y
    return [k for k in sorted({*a, *b}) if k not in a or k not in b or not same(a[k], b[k])], len(b)


def pick_finder(n_jobs):
    """开发：先核，再照登记 h 定。开发可以看数。"""
    batch.need_clean()
    needs("synth", "check")
    X = [x for x in pt.registered() if x["part"] == "dev"]
    bad, n, owed, rows = audit(X, n_jobs)
    other, err = recount() if plan_of("name").exists() else recount(("--only", str(only(X))))
    wrong, false = pt.dev_counts(rows)
    steps = [] if other is None else other["逐帧"]["不同"]
    again = other is not None and {f: {"认错": wrong[f], "误报": false[f]} for f in wrong} == other["开发"]
    ok = not bad and not +(owed - n) and not +(n - owed) and other is not None and not steps and again
    print(f"开发 {len(X)} 份、{n['摆回去 帧']:,} 帧，核对{'全过' if ok else f'没过：停 {bad[:4]} {err} {steps[:4]}'}；另写的脚本逐帧相同 {other and other['逐帧']['帧']:,} 帧")
    if not ok:
        return False
    who = pt.choose(wrong, false)
    for f in ("gdino", "owl"):
        print(f"{f}：40 份第一帧认错 {wrong[f]} 份，没有盘子的 20 局误报 {false[f]} 局")
    print(f"照登记 h：{'两个都认错 5 份以上，停' if who is None else f'用 {who}；把 plate_design.FINDER 改成它，单独提交一次'}")
    batch.write_new({BASE / "dev/pick.json": dump({"wrong": wrong, "false": false, "finder": who, "commit": batch.head(), "ious": {f"{r['cell']} {r['tier']} {r['episode']:03d}": r["first"] for r in rows if r["tier"] != "true"}})})
    return who is not None


def only(X):
    p = BASE / "dev/only.json"
    p.write_text(json.dumps([[x["part"], pt.FOLDER[x["part"]], x["cell"], x["tier"], x["episode"]] for x in X]))
    return p


def golden_same():
    """golden 每一次的 10 组都和 ref 逐步比 → (相同没有, 说明)。"""
    lack = [Path(g).name for g in GOLDENS if not Path(g).exists()]
    if lack:
        return False, f"还没有录：{'、'.join(lack)}"
    good = 0
    for g in GOLDENS:
        p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), GOLDEN, g], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
        good += p.returncode == 0 and sum(x.startswith("相同") for x in p.stdout.splitlines()) == 10
    return good == len(GOLDENS), f"{'、'.join(Path(g).name for g in GOLDENS)} {good} 次各 10 组相同"


def peeks():
    """第 4 条 → (问题, 几局, 几帧)。"""
    bad, frames = [], 0
    for t in pd.tasks("peek"):
        rec = pt.load(BASE / pd.path(t))
        main = pt.load(BASE / {"none": "none", "gone": "gone"}.get(t["cell"], "main") / t["file"])
        old = pt.load(pt.source(t["cell"], t["episode"]))
        want = old["meta"]["walk"]["changed"] + 1 if t["cut"] == "c" else t["cut"]
        got, k = pt.no_peek(rec, main)
        bad += [("没有偷看", pd.path(t), w) for w in got + ([] if k == want and rec["meta"]["git_commit"] == main["meta"]["git_commit"] and rec["meta"]["eye"]["pid"] != main["meta"]["eye"]["pid"] else ["换的那一帧、提交、进程不对"])]
        frames += k
    return bad, len(pd.PEEK), frames


def evidence(cell, e, n):
    return BASE / f"twins/{cell}_ep{e:03d}_n{n:03d}.npz"


def paired(rows):
    """修订那一条：彩色摘要不同的正好是放行的那几帧；每一帧两张图现算、现比 → (过没有, 说明, 逐帧的)。"""
    want, got, bad, each = pt.let_through(), sorted((r["cell"], r["episode"], n) for r in rows if r["part"] == "true" for n in r.get("apart", ())), [], []
    bad += [f"多出来的 {x}" for x in got if x not in want] + [f"少了的 {x}" for x in want if x not in got]
    for c, e, n in want:
        p, (a, b) = evidence(c, e, n), (pt.load(BASE / f"main/steps/{c}_{t}_ep{e:03d}.npz") for t in ("name", "true"))
        if not p.exists():
            bad.append(f"{p.name} 没有证据")
            continue
        with np.load(p) as z:
            w, most, many, on = pt.proof(z["two"], (a["rgb_sha"][n], b["rgb_sha"][n]), pt.rings(a, "truth", [n])[0])
        bad += [f"{p.name} {x}" for x in w]
        each.append([c, e, n, most, many, on])
    ok = not bad and len(each) == len(want) == 8
    return ok, f"{len(got)} 帧；最多差 {max((x[3] or 0 for x in each), default=None)} 级，最多 {max((x[4] or 0 for x in each), default=None)} 个像素，落在盘子真轮廓里的 {sum(x[5] or 0 for x in each)} 个 {bad[:3] or ''}", each


def redraw(job):
    """把放行的一帧反复重画，两种样子都画出来为止 → 名字档那一张、圈好档那一张（没画出来是 None），画了几次。"""
    (c, e, n), shas, most = job
    from cerebel.evaluation import plate as pl
    stage, got, k = HELD["stage"], {}, 0
    while len(got) < 2 and k < most:
        if k % 100 == 0:
            stage.open({"cell": c, "source": pd.source(c, e)})
        stage.put(max(n - 1, 0) if k % 2 else n)
        if k % 2:
            stage.scene.render(pd.CAMERA, pd.SIZE)
        else:
            im = stage.shoot(n)["rgb"]
            if pl.digest(im) in shas:
                got.setdefault(pl.digest(im), im)
        k += 1
    return got, k


def twin_pictures(n_jobs):
    from multiprocessing import get_context
    batch.need_clean()
    lines = [(c, e, n, *(str(pt.load(BASE / f"main/steps/{c}_{t}_ep{e:03d}.npz")["rgb_sha"][n]) for t in ("name", "true"))) for c, e, n in pt.let_through()]
    with get_context("spawn").Pool(n_jobs, set_stage) as pool:
        for c, e, n, a, b in lines:
            t0, got = time.time(), {}
            while len(got) < 2 and time.time() - t0 < 600:
                for g, _ in pool.map(redraw, [((c, e, n), (a, b), 2000)] * n_jobs, chunksize=1):
                    got.update(g)
            if len(got) < 2:
                raise SystemExit(f"{c} {e:03d} 第 {n} 帧十分钟没有把两种样子都画出来：停")
            batch.save_once(evidence(c, e, n), {"two": np.stack([got[a], got[b]]), "meta": np.array(json.dumps({"cell": c, "episode": e, "n": n, "git_commit": batch.head()}))}, 0)
            print(evidence(c, e, n).name, flush=True)
    return True


def verify(n_jobs):
    """每一条都核完再一起看，有一条不过就停、不写报表。"""
    batch.need_clean()
    if not (BASE / AFRESH / "report.json").exists():
        raise SystemExit("合成检查还没有过，不能往下")
    before, many = sealed()
    X, num = pt.registered(), pt.rules()
    bad, n, owed, rows = audit(X, n_jobs)
    peek, games, frames = peeks()
    n.update({"没有偷看 局": games})
    owed.update({"没有偷看 局": 6})
    bad += peek
    plans = {p: load_json(plan_of(p)) for p in (*pd.PARTS, "peek")}
    commits = {plans[p]["commit"] for p in (*pd.PARTS[1:], "peek")}
    same = len(commits) == 1 and all(but_finder(load_json(BASE / w / "report.json")["commit"], next(iter(commits))) for w in ("synth", "check")) and but_finder(plans["dev"]["commit"], next(iter(commits)))
    listed = {x["path"] for x in X} | {pd.path(t) for part in ("peek", "live") for t in pd.tasks(part)}
    there = {str(p.relative_to(BASE)) for d in ("dev", "main", "none", "gone", "peek", "live") for p in (BASE / d / "steps").glob("*.npz")}
    p_bad, p_many, _ = p_rules()
    windows = {c: sum(r["last"] - r["c"] + 1 for r in rows if r["part"] == "name" and r["cell"] == c) for c in pt.CELLS}
    single = tuple(sorted(r["episode"] for r in rows if r["part"] == "name" and r["cell"] == "moved" and r["last"] == r["c"]))
    other, err = recount()
    R = pt.report(rows, num)
    diff, compared = differ(R, other["数"]) if other else ([err], 0)
    mine = {c: sorted([r["episode"], r["c"], r["last"]] for r in rows if r["part"] == "name" and r["cell"] == c) for c in pt.CELLS}
    after, _ = sealed()
    gold, gold_say = golden_same()
    first, synth = load_json(BASE / "check/report.json"), load_json(BASE / AFRESH / "report.json")
    twin_ok, twin_say, twin_each = paired(rows)
    since, since_say = code_since(next(iter(commits)))
    pick = load_json(BASE / "dev/pick.json")
    lone = [json.loads(x) for x in (BASE / "main/queue_name.jsonl").read_text().splitlines()]
    short = [f"{k} 应核 {owed[k]:,}，核了 {n[k]:,}" for k in owed if owed[k] != n[k]]
    items = [[a, b, c] for a, b, c in first["items"]]
    for rule, say in RULES:
        mine_ = [b for b in bad if b[0] == rule]
        counted = "、".join(f"{v:,} {k.split()[1]}" for k, v in n.items() if k.split()[0] == rule)
        items.append([say, not mine_ and not any(s.startswith(rule) for s in short) and bool(counted) and all(v > 0 for k, v in n.items() if k.split()[0] == rule), f"{counted}{f'（{frames} 帧）' if rule == '没有偷看' else ''} {sorted({f'{p} {w}' for _, p, w in mine_})[:3] or ''}"])
        if rule == "同一批图":
            items.append(["5. 圈好档重画的彩色（修订）：摘要不同的正好是登记的 8 帧；每帧两张图现算摘要、各对得上，直接比最多差 1 级", twin_ok, twin_say])
    items += [["6. P 的规矩再核一遍", not p_bad and p_many == 499, f"{p_many} 局"],
              ["主窗：三格一共几步，只有一步的是哪两局，和设计写的相同；另写的脚本逐局相同", windows == num.steps and single == num.single and other is not None and {c: sorted(other["主窗"][c]) for c in pt.CELLS} == mine, f"{'、'.join(f'{v:,}' for v in windows.values())} 步；{single}"],
              ["7. 另写的脚本逐帧重算：位置、点数、面积、历史最大和来源、新鲜没有、为什么、什么时候找、手上的数", other is not None and not other["逐帧"]["不同"] and (other["逐帧"]["局"], other["逐帧"]["帧"]) == (len(X), owed["摆回去 帧"]), err or f"{other['逐帧']['局']:,} 份、{other['逐帧']['帧']:,} 帧 {other['逐帧']['不同'][:3] or ''}"],
              ["7. 另写的脚本重算报表里的每一个数和三条判据", not diff and compared > 0, f"{compared:,} 个 {[d for d in diff[:3]] or ''}"],
              ["8. 合成检查（修订以后重做）：手算例，假批次，故意弄错的每一种都查得出", synth["passed"], f"{len(synth['items'])} 项全过，弄错 {synth['mutants']} 种"],
              ["9. 跑批的提交以后，只改过核对用的那四个文件；数法、判据一字没变", since, since_say],
              ["9. 没有多出来的文件；几批同一个提交，和开发、核对、合成检查的只差选模型那一个常数", there == listed and same, f"{len(there):,} 个文件；提交 {'、'.join(c[:7] for c in commits)}"],
              ["开发定的模型就是正式用的；计时那一批单进程，开跑时显卡上除了系统的桌面程序，没有别的计算程序", pick["finder"] == plans["name"]["finder"] and all(q["jobs"] == 1 and all(any(d in x for d in DESKTOP) for x in q["card before"]) for q in lone), f"{plans['name']['finder']}；{len(lone)} 次跑完；开跑时有 {[x.split(', ', 1)[1] for q in lone for x in q['card before']] or '没有'}"],
              ["设计原文没有变", pt.sha_of(pt.design()) == pt.SHA, f"{pt.BYTES:,} 字节"], ["旧记录、权重：用以后再核一遍", not before and not after and not weights() and many == 11107, f"{many:,} 个文件"], ["golden 10 组不变", gold, gold_say], ["输出不到 20 GB", room() < pd.FULL_DISK, f"{room() / 1e9:.2f} GB"]]
    passed = all(ok for _, ok, _ in items)
    print("\n".join(hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", c] for a, ok, c in items])))
    if not passed:
        print("\n有问题的（前 12 条）：", *[f"- {b[0]} {b[1]} {b[2]}" for b in bad[:12]], *short, *([] if not diff else [f"- 数不同的 {len(diff)} 个：{diff[:12]}"]), "核对没有全过：停。没有写报表", sep="\n")
        return False
    out = BASE / "report"
    batch.write_new({out / "report.json": dump({"R": R, "items": items, "finder": plans["name"]["finder"], "dev": pick, "commit": next(iter(commits)), "report commit": batch.head(), "predictions": pt.predictions(R), "twins": twin_each, "queue": {p: [json.loads(x) for x in (BASE / pd.DIR[p] / f"queue_{p}.jsonl").read_text().splitlines()] for p in (*pd.PARTS, "peek")}}),
                     out / "rows.json": dump([{k: v for k, v in r.items() if k not in ("sec", "tracked", "looked")} for r in rows]), out / "report.md": page(R, items, pick, plans["name"]["finder"], twin_each)})
    print(f"\n核对 {len(items)} 项全过。报表写在 {out}/")
    return True


# ======================================================================
# 报表的样子
# ======================================================================
def page(R, items, dev, finder, pairs):
    V, f = R["判"], lambda v, k=2: "—" if v is None else f"{v:.{k}f}"
    yes = lambda b: "过" if b else "**没过**"
    three = {(t, c): R["三格"][f"{pt.SAY[t]} {pt.SAY[c]}"] for t in ("name", "true") for c in pt.CELLS}
    T, N, G, first = R["耗时"], R["没有盘子"], R["拿走又放回"], R["第一帧"]
    dist = lambda d: [d["个"], f(d.get("中位")), f(d.get("95%")), f(d.get("最大"))]
    L = ["# 看图认盘子（V）· 报表", "", f"认名字的用 {finder}。距离都是毫米，水平的。", "", "## 三条判据（只看名字档）", ""]
    L += hs.table(["判据", "线", "数", "结果"], [["一、看得准", "三格各至少 114 局", "、".join(f"{pt.SAY[c]} {three['name', c]['看准']}/{three['name', c]['局']}" for c in pt.CELLS), yes(V["一"])],
                                                  ["二、跟得上", "95% 的常规跟踪帧不超过 50 毫秒", f"{T['不超过线的']:,}/{T['常规跟踪']['个']:,}（{100 * T['不超过线的'] / T['常规跟踪']['个']:.2f}%）；95% 在 {f(T['常规跟踪']['95%'])} 毫秒以内", yes(V["二"])],
                                                  ["三、没有就说没有", "没有盘子 ≥ 38；拿走时干净 ≥ 38；放回后头一次就对 ≥ 36", f"{N['干净']}/40；{G['拿走时干净']}/40；{G['放回后头一次就对']}/40", yes(V["三"])]])
    L += ["", f"圈好档照第一条同样的判法：{yes(V['圈好档照一'])}。照写死的那张表：**{V['说']}**。", "", "## 看准几局，没看准的是为什么", ""]
    L += hs.table(["档", "格", "看准", "没有数：局 / 步", "过期：局 / 步", "差太多：局 / 步", "主窗的步", "其中差 5 毫米以内的步", "没看准的编号"], [[pt.SAY[t], pt.SAY[c], f"{d['看准']}/{d['局']}", *(f"{d['局 几种'][h]} / {d['步 几种'][h]}" for h in pt.HAND[1:]), d["步"], d["5 毫米以内的步"], "、".join(f"{e:03d}" for e in d["没看准"]) or "没有"] for (t, c), d in three.items()])
    L += ["", "## 新鲜的那几帧，同一帧差多少", ""] + hs.table(["档", "格", "哪一段", "新鲜 / 全部帧", "几成", "中位", "95%", "最大", "5 毫米以内"], [[pt.SAY[t], pt.SAY[c], w, f"{d[f'新鲜 {w}']['个']:,} / {d[f'新鲜 {w}']['帧']:,}", f"{100 * d[f'新鲜 {w}']['个'] / max(d[f'新鲜 {w}']['帧'], 1):.1f}%", *dist(d[f"新鲜 {w}"])[1:], f"{100 * d[f'新鲜 {w}']['5 毫米以内'] / max(d[f'新鲜 {w}']['个'], 1):.1f}%"] for (t, c), d in three.items() for w in ("以前", "主窗", "以后")])
    late = R["关门以后新鲜"]
    L += ["", "“以前”= 拿起碗以前，“以后”= 主窗最后一步以后。关门以后三格合起来：" + "；".join(f"{t} {a:,}/{b:,}，{100 * a / b:.1f}%" for t, (a, b) in late.items()) + "。", "", "## 高度的差；不用深度的那一份（主窗里新鲜的帧）", ""]
    L += hs.table(["档", "格", "报的高度 − 盘子原点：中位", "最低", "最高", "不用深度，水平差：中位", "95%", "最大"], [[pt.SAY[t], pt.SAY[c], *(f(d["高度差"].get(k)) for k in ("中位", "最低", "最高")), *dist(d["不用深度"])[1:]] for (t, c), d in three.items()])
    L += ["", "## 照 P 的规矩重放：最后认的位置差多少", "", "和真值、不晚那一份最后认的位置比。每格写：中位 / 95%，10 毫米以内几局。", ""]
    L += hs.table(["拿谁的数", "格", *(f"晚 {k} 步" for k in range(5)), "一直没认到"], [[who if who == "真值" else f"{pt.SAY[t]}", pt.SAY[c], *(f"{f(v.get('中位'), 1)} / {f(v.get('95%'), 1)}，{v['10 毫米以内']}/{v['个']}" for v in three[t, c]["晚"][who]), "、".join(str(v["没认到"]) for v in three[t, c]["晚"][who])] for t, who in (("name", "眼睛"), ("true", "眼睛"), ("name", "真值")) for c in pt.CELLS])
    L += ["", "## 名字档的第一帧、重找", "", f"认对：{first['认对 份']}/{first['份']} 份（去重），{first['认对 局']}/{first['局']} 局。交并比最小 {f(first['交并比']['最小'], 3)}，中位 {f(first['交并比']['中位'], 3)}。认错成了：{first['认错成了'] or '没有认错的'}；是 {first['认错的'] or '没有'}。", ""]
    L += hs.table(["格", "重找几次", "找到几次", "有重找的局"], [[c, d["找"], d["找到"], d["有重找的局"]] for c, d in R["重找"].items()])
    L += ["", "## 耗时（正式名字档 359 局，单进程，毫秒）", ""] + hs.table(["", "帧", "中位", "95%", "最大"], [[k, f"{T[k]['个']:,}", *dist(T[k])[1:]] for k in ("常规跟踪", "全部", "第一帧", "重找")])
    L += ["", f"整段平均每帧 {f(T['全部'].get('平均'))} 毫秒。照每秒 20 张送图，最多积压 {T['最多积压']} 张；有过积压的 {T['积压过的局']} 局。只是从图和深度到手算到报出位置，不含拍照、传图。", "", "## 没有盘子", "", f"干净 {N['干净']}/{N['局']} 局。误报的（编号，几帧）：{N['误报'] or '没有'}。", "", "## 拿走又放回，逐局", ""]
    L += [f"第 0～4 帧看对过 {G['第 0～4 帧看对过']} 局；第 7～24 帧干净 {G['拿走时干净']} 局；第 25～44 帧头一次报的就对 {G['放回后头一次就对']} 局；三样都做到 {G['三样都做到']} 局。", ""]
    L += hs.table(["编号", "0～4 看对过", "第 5、6 帧还报几帧", "7～24 干净", "放回后头一次报在第几帧", "差几毫米", "对"], [[f"{e:03d}", "是" if a else "否", b, "是" if c else "否", "没报" if d is None else d, f(g), "是" if h else "否"] for e, a, b, c, d, g, h in G["逐局"]])
    L += ["", "## 没量到的帧", ""] + hs.table(["", *("历史最大还没建立", "建立了，来源那一帧对得上盘子", "对不上"), *pt.WHY], [[k, *(f"{v:,}" for v in d.values())] for k, d in R["没量到的帧"].items()])
    L += ["", "对得上 = 历史最大来源那一帧的圈，和当时看得见的真轮廓交并比 ≥ 0.5。不到 0.5 只说对不上：来自别的东西会低，被挡住也会低。", "", "## 新鲜的圈落在谁身上（像素，合计）", ""] + hs.table(["", *pt.LAYERS], [[k, *(f"{v:,}" for v in d.values())] for k, d in R["圈落在"].items()])
    P = pt.predictions(R)
    L += ["", "## 预测", "", f"成立 {sum(p[4] for p in P)}/{len(P)}：Claude {sum(p[4] for p in P if p[0] == 'Claude')}/7，Astra {sum(p[4] for p in P if p[0] == 'Astra')}/7。", ""] + hs.table(["谁", "第几条", "说的", "实际", "成立"], [[a, b, c, d, "是" if e else "否"] for a, b, c, d, e in P])
    L += ["", "## 开发：选认名字的", ""] + hs.table(["", "40 份第一帧认错", "没有盘子的 20 局误报"], [[k, dev["wrong"][k], dev["false"][k]] for k in ("gdino", "owl")]) + ["", f"照登记的次序用 {finder}。"]
    L += ["", "## 圈好档另画的画面，彩色和名字档不同的那几帧", "", "36,455 帧里只有这几帧；深度、真轮廓、真盘子全部逐位相同。", ""] + hs.table(["格", "编号", "第几帧", "最多差几级", "几个像素", "落在盘子真轮廓里的"], [[pt.SAY[c], f"{e:03d}", *v] for c, e, *v in pairs])
    return "\n".join(L + ["", "## 核对", ""] + hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", c] for a, ok, c in items])) + "\n"


# ======================================================================
# 8 张图：照登记写死的次序挑
# ======================================================================
def chosen(rows):
    """→ [(哪一局, 第几帧, 为什么挑它)]。"""
    at = {(r["part"], r["cell"], r["episode"]): r for r in rows}
    out = [(at["name", c, 10], n, say) for c in pt.CELLS for n, say in ((at["name", c, 10]["c"], "拿起碗那一步"), (at["name", c, 10]["last"], "主窗最后一步"))]
    bad = [(r, 0, "第一帧认错") for c in pt.CELLS for r in rows if r["part"] == "name" and r["cell"] == c and not r["first"]["right"]]
    bad += [(r, None, "没有盘子却报了") for r in rows if r["part"] == "none" and not r["clean"]] + [(r, None, "拿走了还报") for r in rows if r["part"] == "gone" and not r["quiet"]]
    return out + bad[:2], len(bad)


def figs(n_jobs):
    from PIL import Image, ImageDraw, ImageFont

    from cerebel.evaluation import plate as pl
    out = BASE / "report/figs"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    X = [x for x in pt.registered() if x["part"] in ("name", "none", "gone")]
    rows = audit(X, n_jobs)[3]
    picks, many = chosen(rows)
    out.mkdir(parents=True)
    fonts = [f for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc") if Path(f).exists()]
    font = ImageFont.truetype(fonts[0], 18) if fonts else ImageFont.load_default()
    edge = lambda m: m & ~pt.one_in(m)
    stage, told = None, []
    for i, (r, n, why) in enumerate(picks):
        x = next(x for x in X if (x["part"], x["cell"], x["episode"]) == (r["part"], r["cell"], r["episode"]))
        rec, p = pt.load(BASE / x["path"]), BASE / x["path"]
        if n is None:
            n = int(np.flatnonzero(rec["fresh"][7:25])[0] + 7 if r["cell"] == "gone" else np.flatnonzero(rec["fresh"])[0])
        whole = p.parent.parent / "full" / p.name
        if whole.exists():
            rgb = pt.load(whole)["rgb"][n]
        else:                                                       # 没存整图的，重画一张
            stage = stage or pl.Stage()
            stage.open({"cell": x["cell"], "source": x["source"], "plate": pt.source("moved", x["episode"]) if x["cell"] == "gone" else None})
            rgb = stage.shoot(n)["rgb"]
        if pl.digest(rgb) != rec["rgb_sha"][n]:
            raise SystemExit(f"{x['path']} 第 {n} 帧重画的和当时的摘要不同")
        im = np.array(rgb)
        im[edge(pt.rings(rec, "truth", [n])[0])] = (0, 220, 0)
        im[edge(pt.rings(rec, "ring", [n])[0])] = (255, 0, 255)
        big = Image.fromarray(im).resize((1024, 1024), Image.NEAREST)
        page_ = Image.new("RGB", (1024, 1024 + 64), "white")
        page_.paste(big, (0, 64))
        gap = 1000 * float(np.hypot(*(rec["pos"][n] - rec["plate"][n])[:2]))
        say = f"{pt.SAY[x['cell']]} {x['episode']:03d} 第 {n} 帧（{why}）：{pt.WHY[rec['why'][n]]}，手上的数" + (f"是第 {rec['of'][n]} 帧的，" + (f"差 {gap:.1f} 毫米" if gap < 1000 else "盘子不在") if rec["of"][n] >= 0 else "没有")
        ImageDraw.Draw(page_).text((8, 6), say + "\n绿 = 真轮廓，紫 = 看到的圈", fill="black", font=font)
        name = f"{i + 1}_{x['cell']}_ep{x['episode']:03d}_n{n:03d}.png"
        page_.save(out / name)
        told.append([name, say])
    if stage:
        stage.close()
    (out / "list.json").write_text(dump({"figs": told, "wrong ones in all": many}))
    print(*[f"{a}：{b}" for a, b in told], f"误报或认错的一共 {many} 个" + ("，没有可画的" if not many else ""), sep="\n")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=pd.OUT)
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("what", choices=["fetch", "synth", "check", "run", "pick", "twins", "verify", "figs", "worker"])
    p.add_argument("rest", nargs="*")
    a = p.parse_args()
    BASE = Path(a.out)
    if a.what == "synth":
        from cerebel.evaluation import plate_synth
        ok = plate_synth.main(BASE / AFRESH, sys.modules["__main__"])
    elif a.what == "worker":
        worker(a.rest[0], int(a.rest[1]), int(a.rest[2]))
        ok = True
    elif a.what == "run":
        ok = run(a.rest[0], a.jobs or pd.JOBS)
    else:
        ok = {"fetch": lambda n: fetch(), "check": check, "pick": pick_finder, "twins": twin_pictures, "verify": verify, "figs": figs}[a.what](a.jobs or {"check": 6, "twins": 8}.get(a.what, 14))
    sys.exit(0 if ok else 1)
