"""新入口 · 乙的核对（docs/gen2/new_entry.md 第 11 节和"乙"那一节）。不是新实验：重放旧记录，再真的打字走一遍；不报成功率。清单在 evaluation/entry_b_design.py，剧本在 entry_b_script.py。

    python scripts/gen2_entry_b.py synth            # 第 3 条：合成检查；假批次从头走完核对，再故意弄错，都要停下 → synth/
    python scripts/gen2_entry_b.py run replay       # 第 1 条：重放 135 个，走新入口的装配和传话
    python scripts/gen2_entry_b.py run cut          # 第 2 条：插话 30 个
    python scripts/gen2_entry_b.py typed            # 第 4 条：另开 scripts/chat_entry.py，从标准输入一行行喂，看到它打印的话再回 → typed/
    python scripts/gen2_entry_b.py verify           # 核对，另写的脚本重算一遍对得上，才写报表 → main/
第 5 条（不用新入口的都不变）用 scripts/refactor/run_golden.sh。打字用的脚本是 scripts/chat_entry.py。

输出在 runs/gen2_entry_b/（--out 换目录），不覆盖已有的；跑批的办法见 evaluation/batch.py：都在同一个没有未提交改动的提交上跑。
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import entry_b_design as bd
from cerebel.evaluation import entry_b_script as es
from cerebel.evaluation import entry_b_stats as bs
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation.batch import load_json

BASE = Path(bd.OUT)
AGAIN, CHAT = (Path(__file__).with_name(x) for x in ("gen2_entry_b_recount.py", "chat_entry.py"))
INIT, SEED = 1, 0                                                   # 打字那一遍的起点和第一轮的种子（以后每轮加 1000）
WHOLE = {"打开炉子": "turn on the stove", "打开上层抽屉": "open the top drawer of the cabinet", "拿起碗": "拿起碗", "把盘子推到炉子前": "push the plate to the front of the stove"}
GROUP = {"run": "不停", "stop": "停后继续", "drop": "取消", "swap": "换", "card": "照卡片"}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def meta_of(path):
    with np.load(path) as z:
        return json.loads(str(z["meta"]))


def tasks_of(name, root="."):
    """清单，连从旧记录推出来的时刻表（写进 plan.json，跑之前就定了）。"""
    out = []
    for t in bd.tasks(name):
        m = meta_of(Path(root) / t["old"])
        times = bd.times(m, (t["nth"], m["f"]) if name == "cut" else None)
        out.append(dict(t, seed=m["seed"], start=m["start"], times={**times, "when": {str(k): v for k, v in sorted(times["when"].items())}, "late": {str(k): v for k, v in times["late"].items()}}))
    return out


def one_commit():
    for x in bd.BATCHES:
        p = BASE / x / "plan.json"
        if p.exists() and load_json(p)["commit"] != batch.head():
            raise SystemExit(f"几样要在同一个提交上跑：现在的提交和 {x} 的不同")


def run(name, n_jobs):
    needs()
    one_commit()
    return batch.launch(__file__, BASE / name, name, {"tasks": tasks_of(name)}, n_jobs, ("--out", str(BASE)))


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.entry_b import replay
    from cerebel.evaluation.entry_rig import CARDS, UPPER, teach
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = [t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    scene = LiberoGoalScene(specs[pd.SCENE]["task_id"], substeps=True)
    starts = list(scene.init_states)
    with tempfile.TemporaryDirectory() as d:
        root = teach(d)                                             # 每个进程现造一份，内容记进每个记录
        memory = {"upper": sha(root / UPPER), **{p.stem: sha(p) for p in sorted((root / CARDS).glob("*.json"))}}
        for t in todo:
            t0, log = time.time(), sg.SwapLog(scene, pd.STOVE_GOAL)
            r = replay(scene, kit, root, t["times"], starts[t["start"]], t["seed"], log)
            meta = dict(info, **{k: v for k, v in t.items() if k != "batch"}, group=t["batch"], batch=name, **r, memory=memory, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), seconds=round(time.time() - t0, 2))
            batch.save_once(out / t["file"], log.arrays(meta), i)
            print(t["file"], flush=True)
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 真的打字走一遍
# ======================================================================
def feed(out, init=INIT, seed=SEED, script=es.SCRIPT, quiet=90.0, extra=()):
    """另开打字的脚本，一行行喂；只看它打印的字。→ 走完没有。transcript.txt 是完整的对话。quiet：多少秒没有等到就算卡住。"""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    p = subprocess.Popen([sys.executable, "-u", str(CHAT), "--no_show", "--no_video", "--init", str(init), "--seed", str(seed), "--out", str(out), *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1"))
    screen, talk, human, t0 = queue.Queue(), [], es.Human(script), time.monotonic()

    def look():
        for line in p.stdout:
            screen.put(line.rstrip("\n"))
        screen.put(None)
    threading.Thread(target=look, daemon=True).start()
    last, alive = time.monotonic(), True
    while alive and time.monotonic() - last < quiet:
        now = time.monotonic()
        try:
            line = screen.get(timeout=0.02)
            alive = line is not None
            if line is not None and (line.startswith("[") and "步]" in line[:12] or line.startswith(("——", "结束"))):      # 别的是仿真自己打印的
                talk.append(line)
                human.see(now, line)
        except queue.Empty:
            pass
        x = human.next(time.monotonic())
        if x is not None:
            talk.append(f"> {x}")
            p.stdin.write(x + "\n")
            p.stdin.flush()
            last = time.monotonic()
        elif human.over and p.poll() is not None and screen.empty():
            break
    if p.poll() is None:
        try:
            p.wait(20 if human.over else 0.1)
        except subprocess.TimeoutExpired:
            p.kill()
            talk.append("（卡住了，关掉了）")
    ok = human.over and p.returncode == 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.txt").write_text("\n".join(talk) + "\n")
    print("\n".join(talk), f"\n{'走完了' if ok else '没有走完'}，{time.monotonic() - t0:.0f} 秒", sep="\n")
    return ok


def typed():
    batch.need_clean()
    needs()
    one_commit()
    return feed(BASE / "typed")


# ======================================================================
# 核对
# ======================================================================
def load(name, plan, t):
    rec = hs.load(BASE / name / t["file"])
    want = {**{k: v for k, v in t.items() if k != "batch"}, "group": t["batch"], "batch": name, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return rec, [f"{name}/{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]


def one_replay(plan, root, t):
    rec, bad = load("replay", plan, t)
    n, s, x = bs.same_check(rec, hs.load(Path(root) / t["old"]), t["batch"])
    return {"file": t["file"], "group": t["batch"], "steps": n, "stage": s, "bad": bad + [f"{t['file']}：{y}" for y in x], "asks": sum(q["kind"] == "ask" for q in rec["meta"]["told"])}


def one_cut(plan, t):
    rec, bad = load("cut", plan, t)
    step = next(int(k) for k, v in t["times"]["when"].items() if v in bd.CUTS and int(k) == (rec["meta"]["f"] + bd.CUT_WAIT if t["nth"] % 2 == 0 else min(int(q) for q, w in t["times"]["when"].items() if w.startswith("放到")) + bd.CUT_PLACE))
    word = t["times"]["when"][str(step)]
    n, step, x = bs.cut_check(rec, hs.load(BASE / "replay" / t["base"]), (step, word, WHOLE[word]))
    ok = word == bd.CUTS[t["nth"] // 2 % 4]
    return {"file": t["file"], "steps": n, "step": step, "word": word, "bad": bad + [f"插话 {t['file']}：{y}" for y in x] + ([] if ok else [f"插话 {t['file']}：插的是“{word}”"])}


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def numbers(rep, cut, session, rounds, rows):
    """报表里的数：另写的脚本要全都对得上。"""
    n = Counter(r["group"] for r in rep)
    stops = [h for s in session for h in s["heard"] if h["text"] in bs.STOPS]
    late = [next(e["step"] for e in s["events"] if e["kind"] == bs.STOPS[h["text"]] and e["step"] >= h["step"]) - h["step"] for s in session for h in s["heard"] if h["text"] in bs.STOPS]
    return {**{f"重放 {k}": n[k] for k in bd.GROUPS}, **{f"重放 {k} 步": sum(r["steps"] for r in rep if r["group"] == k) for k in bd.GROUPS}, "重放 不同的回合": sum(bool(r["bad"]) for r in rep), "stage 不同的步": sum(r["stage"] for r in rep), "问的次数": sum(r["asks"] for r in rep), "插话": len(cut), "插话 步": sum(r["steps"] for r in cut), "插话 不同的回合": sum(bool(r["bad"]) for r in cut),
            **{f"插“{w}”": sum(r["word"] == w for r in cut) for w in bd.CUTS}, "打字 轮": len(session), "打字 句": len(rows), "打字 步": sum(s["steps"] for s in session), "停和取消": len(stops), "最多隔几步": max(late, default=0), "停住的步": int(sum(np.isin(r["mode"], ["paused", "still"]).sum() for r in rounds)), "没有回话的": sum(not any(t["word"] == h["i"] for s in session for t in s["told"]) for s in session for h in s["heard"])}


def again(mine, root):
    p = subprocess.run([sys.executable, str(AGAIN), str(BASE), "--root", str(root)], capture_output=True, text=True)
    if p.returncode:
        return [f"另写的脚本出错：{p.stderr[-600:]}"]
    b = json.loads(p.stdout)
    return [f"{k}：{mine.get(k)}，另算 {b.get(k)}" for k in sorted(set(mine) | set(b)) if mine.get(k) != b.get(k)]


def verify(n_jobs=14, root=".", script=None):
    batch.need_clean()
    needs()
    plans, bad = {}, []
    for name in bd.BATCHES:
        plan = plans[name] = load_json(BASE / name / "plan.json")
        bad += [] if plan["tasks"] == json.loads(json.dumps(tasks_of(name, root))) else [f"{name}/plan.json 的清单、时刻表与设计不同"]
        there, want = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}, {t["file"] for t in plan["tasks"]}
        bad += [f"{name}：多出来或者少了 {sorted(there ^ want)[:3]}"] if there != want else []
    session, rounds = bs.load_session(BASE / "typed")
    commits = {p["commit"] for p in plans.values()} | {s["git_commit"] for s in session}
    bad += [] if len(commits) == 1 and not any(s["git_dirty"] for s in session) and len({(s["ckpt_sha256"], s["ema"]) for s in session} | {(p["ckpt_sha256"], p["ema"]) for p in plans.values()}) == 1 else [f"几样不在同一个提交、同一个模型上，或者有未提交的改动：{commits}"]
    items = [("6. 齐全，同一个提交，没有未提交的改动；清单和时刻表由旧记录另推", not bad, f"{sum(len(p['tasks']) for p in plans.values())} 个记录、打字 {len(session)} 轮，提交 {plans['replay']['commit'][:7]}，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    with Pool(n_jobs) as pool:
        rep, cut = pool.map(partial(one_replay, plans["replay"], root), plans["replay"]["tasks"], chunksize=2), pool.map(partial(one_cut, plans["cut"]), plans["cut"]["tasks"], chunksize=2)
    rows, talk = bs.typed_check(session, rounds, script or es.WANT)
    x, y, mine = [b for r in rep for b in r["bad"]], [b for r in cut for b in r["bad"]], None
    items += [("1. 重放：同一张时刻表走新入口，总长、每一列、采样前的历史、随机流逐位相同，报的事、锁、清单意思相同；只差写死的那几样", not x, "；".join(f"{GROUP[g]} {sum(r['group'] == g for r in rep)} 个 {sum(r['steps'] for r in rep if r['group'] == g):,} 步" for g in bd.GROUPS) + f"。不同 {len(x)}；stage 不同的 {sum(r['stage'] for r in rep):,} 步都在停满到退开那一段"),
              ("2. 手里拿着碗时插一句不该接的：每步逐位相同，只多一次拒绝", not y, f"{len(cut)} 个、{sum(r['steps'] for r in cut):,} 步，不同 {len(y)}"),
              ("4. 真的打字走一遍：每句话都有回话、意思对；停、取消最多隔一步生效，之后只有停住的命令；没有一句丢掉或者做两遍", not talk, f"{len(session)} 轮、{len(rows)} 句、{sum(s['steps'] for s in session):,} 步，问题 {len(talk)}")]
    if x or y or talk:
        return refuse(items, x + y + talk)
    mine = json.loads(json.dumps(numbers(rep, cut, session, rounds, rows)))
    differ = again(mine, root)
    items.append(("6. 另写的脚本从原始记录重算", not differ, f"{len(mine)} 个数，不同 {len(differ)}"))
    if differ:
        return refuse(items, differ)
    q = {n: [json.loads(z) for z in open(BASE / n / "queue.jsonl")] for n in bd.BATCHES}
    say = [[r["round"], r["word"], "—" if r["step"] is None else r["step"], "；".join(f"{a}：{c}" for a, _, c in r["told"])] for r in rows]
    text = ["# 新入口 · 乙：重放、插话、打字", "", "不是新实验，没有成功率。", "", *item_table(items), "## 打字走一遍，每句话的回话", "", "数字是第几步。", "", *hs.table(["轮", "说的", "说的时候走到第几步", "回话"], say), "完整的对话在 typed/transcript.txt。", "", f"开销：重放 {sum(z['wall'] for z in q['replay']):.0f} 秒，插话 {sum(z['wall'] for z in q['cut']):.0f} 秒，{q['replay'][-1]['jobs']} 并发", ""]
    batch.write_new({BASE / "main/report.json": dump({"passed": True, "commit": plans["replay"]["commit"], "report_commit": batch.head(), "items": plain(items), "numbers": mine, "replay": rep, "cut": cut, "typed": rows}), BASE / "main/report.md": "\n".join(text)})
    print("\n".join(text))
    return True


# ======================================================================
# 合成检查、假批次
# ======================================================================
def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_task(base, root, commit, t):
    """假的旧记录 → 走新入口 → 假的新记录；run 的另做一个插话的。"""
    from cerebel.evaluation import entry_b_synth as syn
    old, make = syn.fake_pair(t)
    if not syn.usable(t, old):
        return None
    save(Path(root) / t["old"], old)
    info = {"git_commit": commit, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "start": old["meta"].get("start", 0)}
    new, _ = syn.fake_new(t, old, make, syn.fake_root())
    save(Path(base) / "replay" / t["file"], new, **info, group=t["batch"], batch="replay", old=t["old"], file=t["file"], way=t["way"])
    return t


def fake_cut(base, root, commit, t):
    from cerebel.evaluation import entry_b_synth as syn
    old, make = syn.fake_pair(t)
    new, _ = syn.fake_new(t, old, make, syn.fake_root(), cut=(t["nth"], old["meta"]["f"]))
    save(Path(base) / "cut" / t["file"], new, git_commit=commit, git_dirty=False, ckpt_sha256="x", ema="y", ema_after="y", start=old["meta"].get("start", 0), group="cut", batch="cut", old=t["old"], file=t["file"], way=t["way"], nth=t["nth"], base=t["base"])


def threads():
    import torch
    torch.set_num_threads(1)


def fake(root, n_jobs=14):
    """假批次：假的旧记录 → 重放 → 插话 → 打字（同一份剧本、同一个人）→ 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from cerebel.evaluation import entry_b_synth as syn
    keep, real, said, out, commit = BASE, bd.tasks, io.StringIO(), [], batch.head()
    BASE, old_root = Path(root) / "base", Path(root) / "旧的"
    try:
        (BASE / "synth").mkdir(parents=True)
        (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": commit}))
        syn.fake_root()                                             # 开进程之前教好，大家只读
        with Pool(n_jobs, initializer=threads) as pool:
            kept = [t for t in pool.starmap(fake_task, [(str(BASE), str(old_root), commit, t) for t in real("replay")], chunksize=2) if t]
            run_ = [t for t in kept if t["batch"] == "run"]
            cuts = [dict(t, batch="cut", nth=i, base=t["file"], file=t["file"].replace("run/", "")) for i, t in enumerate(run_)]
            pool.starmap(fake_cut, [(str(BASE), str(old_root), commit, t) for t in cuts], chunksize=2)
        bd.tasks = lambda name: {"replay": kept, "cut": cuts}[name]
        for name in bd.BATCHES:
            T = tasks_of(name, old_root)
            for t in T:                                             # 时刻表、种子也写进假记录，和真的一样
                p = BASE / name / t["file"]
                rec = hs.load(p)
                save(p, rec, **{k: v for k, v in t.items() if k != "batch"})
            (BASE / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": commit, "ckpt_sha256": "x", "ema": "y"}))
            (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": n_jobs}))
        S, R = syn.fake_session(syn.fake_root())
        (BASE / "typed").mkdir()
        with open(BASE / "typed/session.jsonl", "w") as f:
            f.writelines(json.dumps(dict(s, git_commit=commit, git_dirty=False, ckpt_sha256="x", ema="y"), ensure_ascii=False) + "\n" for s in S)
        for s, r in zip(S, R):
            np.savez(BASE / f"typed/round{s['round']}.npz", **r)
        ok = lambda: verify(n_jobs, old_root)
        with contextlib.redirect_stdout(said):
            went = ok()
        n = sum(1 for _ in BASE.rglob("*.npz"))
        out.append((f"假批次从头走完核对（{n} 个假记录）", bool(went) and (BASE / "main/report.md").exists(), f"重放 {len(kept)}、插话 {len(cuts)}、打字 {len(S)} 轮，另写的脚本重算都走通" if went else said.getvalue()[-3000:]))
        if went:
            shutil.rmtree(BASE / "main")
            caught = spoils(ok)
            out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(caught.values()), f"{len(caught)} 种，没停下的 {[k for k, v in caught.items() if not v]}：" + "、".join(caught)))
    finally:
        BASE, bd.tasks = keep, real
    return out


def spoils(ok):
    """→ {弄错了什么: 停下了没有}。每种改完试一遍，再改回来。"""
    got, T = {}, load_json(BASE / "replay/plan.json")["tasks"]
    pick = lambda g: BASE / "replay" / next(t["file"] for t in T if t["batch"] == g)
    cut = BASE / "cut" / load_json(BASE / "cut/plan.json")["tasks"][0]["file"]

    def attempt(what, paths, change):
        was = {p: p.read_bytes() for p in paths}
        change()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                went = ok()
        except SystemExit:
            went = False
        got[what] = not went and not (BASE / "main").exists()
        shutil.rmtree(BASE / "main", ignore_errors=True)            # 没停下的会写出报表：在临时目录里，删掉再试下一种
        for p, b in was.items():
            p.write_bytes(b)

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

    def line(n, f):
        def change():
            xs = [json.loads(x) for x in open(BASE / "typed/session.jsonl")]
            f(xs[n])
            (BASE / "typed/session.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs))
        return [BASE / "typed/session.jsonl"], change
    for g in bd.GROUPS:
        attempt(f"{GROUP[g]}：命令差一位", *record(pick(g), lambda r: r["action_cmd"].__setitem__((12, 1), 1e-300)))
    attempt("照卡片：随机流", *record(pick("card"), lambda r: r["meta"]["samples"][-1].update(noise="x")))
    attempt("插话：多动了一步", *record(cut, lambda r: r["action_cmd"].__setitem__((40, 0), 1e-300)))
    attempt("插话：没有拒绝", *record(cut, lambda r: r["meta"].update(events=[e for e in r["meta"]["events"] if e["kind"] != "refused"])))
    attempt("少一个记录", [pick("swap")], pick("swap").unlink)
    attempt("时刻表改了", *rewrite(BASE / "replay/plan.json", lambda x: x["tasks"][0]["times"].update(end=1)))
    attempt("没有提交干净", *record(pick("run"), lambda r: r["meta"].update(git_dirty=True)))
    attempt("不在同一个提交上", *line(0, lambda s: s.update(git_commit="别的")))
    attempt("打字：丢了一句", *line(1, lambda s: s["heard"].pop(2)))
    attempt("打字：回的意思不对", *line(0, lambda s: next(t for t in s["told"] if t["kind"] == "hint").update(text="x")))
    keep = bs.STOPS
    bs.STOPS = {"停": "paused"}
    try:
        attempt("报表少数了取消，另写的脚本对不上", [], lambda: None)
    finally:
        bs.STOPS = keep
    return got


def synth():
    from cerebel.evaluation import entry_b_synth as syn
    batch.need_clean()
    with tempfile.TemporaryDirectory() as d:
        items = syn.items(d) + fake(Path(d) / "fake")
    ok, lines = all(x for _, x, _ in items), ["# 乙：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" for name, ok, _ in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {c: sub.add_parser(c) for c in ("synth", "run", "typed", "verify", "worker")}
    for p in P.values():
        p.add_argument("--out", default=bd.OUT)
    P["run"].add_argument("--jobs", type=int, default=14)
    for c in ("run", "worker"):
        P[c].add_argument("batch", choices=bd.BATCHES)
    P["worker"].add_argument("i", type=int)
    P["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else typed() if a.cmd == "typed" else verify()) else 1)


if __name__ == "__main__":
    main()
