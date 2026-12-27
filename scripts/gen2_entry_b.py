"""新入口 · 乙的核对（docs/gen2/new_entry.md 第 11 节和"乙"那一节）。不是新实验：重放旧记录，再真的打字走一遍；不报成功率。清单在 evaluation/entry_b_design.py，剧本在 entry_b_script.py。

    python scripts/gen2_entry_b.py synth            # 第 3 条：合成检查；假批次从头走完核对，再故意弄错，都要停下 → synth/
    python scripts/gen2_entry_b.py run replay       # 第 1 条：重放 135 个，走新入口的装配和传话
    python scripts/gen2_entry_b.py run cut          # 第 2 条：插话 30 个
    python scripts/gen2_entry_b.py stuck            # 第一遍打字卡住的那一轮，按步号重放一次，只查碗是怎么没放成的 → stuck/
    python scripts/gen2_entry_b.py typed            # 第 4 条：另开 scripts/chat_entry.py，从标准输入一行行喂，看到它打印的话再回 → typed/
    python scripts/gen2_entry_b.py strike           # 另开 scripts/chat_entry.py，真的给它发 Ctrl+C，三次 → strike/
    python scripts/gen2_entry_b.py verify           # 核对，另写的脚本重算一遍对得上，才写报表 → main/
第 5 条（不用新入口的都不变）用 scripts/refactor/run_golden.sh。打字用的脚本是 scripts/chat_entry.py。

输出在 runs/gen2_entry_b_fix4/（--out 换目录；第一遍的在 runs/gen2_entry_b/，后面几遍的在 runs/gen2_entry_b_fix/、_fix2/、_fix3/），不覆盖已有的；跑批的办法见 evaluation/batch.py：都在同一个没有未提交改动的提交上跑。
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import queue
import shutil
import signal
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
def feed(out, init=INIT, seed=SEED, human=None, chat=CHAT, extra=()):
    """另开打字的脚本，一行行喂；只看它打印的字。→ 三轮都各有一次从头走完没有。transcript.txt 是完整的对话。
    没做成就说重来，同一轮最多 3 次（见 entry_b_script.Human）；卡住了先关输入（等于说"退出"），让脚本把这一轮存下来。"""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    p = subprocess.Popen([sys.executable, "-u", str(chat), "--no_show", "--no_video", "--init", str(init), "--seed", str(seed), "--out", str(out), *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1"))
    screen, talk, human, t0, shut = queue.Queue(), [], human or es.Human(), time.monotonic(), None

    def look():
        for line in p.stdout:
            screen.put(line.rstrip("\n"))
        screen.put(None)
    threading.Thread(target=look, daemon=True).start()
    while True:
        try:
            line = screen.get(timeout=0.02)
            if line is None:                                        # 脚本自己走完、存好、关了
                break
            if line.startswith("[") and "步]" in line[:12] or line.startswith(("——", "结束")):      # 别的是仿真自己打印的
                talk.append(line)
                human.see(time.monotonic(), line)
        except queue.Empty:
            pass
        now = time.monotonic()
        x = human.next(now) if shut is None else None
        if x is not None:
            talk.append(f"> {x}")
            p.stdin.write(x + "\n")
            p.stdin.flush()
        elif shut is None and human.stuck(now):
            talk.append(f"（{human.quiet:.0f} 秒什么都没等到，关输入）")
            p.stdin.close()
            shut = now
        elif shut is not None and now - shut > 60:                  # 关了输入还不走：硬关
            p.kill()
            talk.append("（关了输入 60 秒还没有走，硬关）")
            break
    p.wait()
    ok = human.over and not human.lost and shut is None and p.returncode == 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.txt").write_text("\n".join(talk) + "\n")
    print("\n".join(talk), f"\n{'三轮都从头走完了' if ok else '没有都走完'}：{[(f'第 {a} 轮第 {b} 次', '走完' if c else d) for a, b, c, d in human.log]}，{time.monotonic() - t0:.0f} 秒", sep="\n")
    return ok


STUCK = {"when": {11: ["开饭"], 21: ["备餐"], 89: ["放到柜顶"], 122: ["换成盘子"], 371: ["退出"]}, "late": {110: ["停"]}}      # 第一遍屏幕上的步号
SEEN = [(11, "听不懂：开饭"), (22, "好，备餐"), (79, "放到哪儿？"), (90, "放到柜顶，之后接着做备餐"), (110, "好，这就停"), (111, "停住了"), (122, "换成盘子"), (131, "换成放到盘子了"), (370, "超时，没做成：放到盘子")]


def stuck():
    """第一遍打字卡住的那一轮：同样的起点和种子，按屏幕上的步号重放。先对步号，对不上就停；再看碗是怎么没放成的。"""
    batch.need_clean()
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import entry_b as eb
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.entry_rig import assemble, drive, teach
    kit, specs, info = batch.rig()
    scene = LiberoGoalScene(specs[pd.SCENE]["task_id"], substeps=True)
    with tempfile.TemporaryDirectory() as d:
        root, state = teach(d), scene.reset(scene.init_states[INIT], seed=SEED)
        rig = assemble(kit, scene, root, lambda s: scene.check(kit.goals[s]), middle=eb.Wide)
        relay, log = eb.Timed(rig.words, STUCK["when"]), sg.SwapLog(scene, pd.STOVE_GOAL)
        r = drive(rig, relay, scene, state, SEED, log=log, late=STUCK["late"])
    strip = [{k: v for k, v in t.items() if k != "t"} for t in relay.told]
    batch.save_once(BASE / "stuck/round.npz", log.arrays(dict(info, init=INIT, seed=SEED, **r, told=strip)), 0)
    scene.close()
    rec = hs.load(BASE / "stuck/round.npz")
    fact = bs.unplaced(rec, next(t["step"] for t in strip if t["kind"] == "switched"), 9)
    same = len(strip) == len(SEEN) + 1 and all(t["step"] == a and b in t["text"] for t, (a, b) in zip(strip, SEEN))
    text = ["# 第一遍打字卡住的那一轮：按步号重放，只查原因", "", f"步号和第一遍的屏幕{'全都一样' if same else '**对不上**'}。", "", *hs.table(["", ""], [[k, v] for k, v in fact.items()])]
    batch.write_new({BASE / "stuck/report.json": dump({"same": same, "commit": batch.head(), "told": strip, "fact": fact}), BASE / "stuck/report.md": "\n".join(text)})
    print("\n".join(text))
    return same


def typed():
    batch.need_clean()
    needs()
    one_commit()
    return feed(BASE / "typed")


# ======================================================================
# 真的按 Ctrl+C
# ======================================================================
LIMIT, TIMES = 150.0, 3                                             # 一次最多几秒；b 没撞到要造的先后，最多几次


def press_once(which, out, chat=CHAT, limit=LIMIT):
    """另开打字的脚本，喂两句，给它（只给它）发一次 Ctrl+C，等它自己结束。输入一直开着，不靠关输入让它退；到时间还没走就关掉它，算没过。→ (屏幕上的字, 返回码)。"""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    p = subprocess.Popen([sys.executable, "-u", str(chat), "--no_show", *([] if which == "a" else ["--no_video"]), "--init", str(INIT), "--seed", str(SEED), "--out", str(out)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1"))
    lines, talk, seen, t0, ended = [], [], threading.Condition(), time.monotonic(), []

    def look():
        for line in p.stdout:
            with seen:
                lines.append(line.rstrip("\n"))
                if line.startswith("[") and "步]" in line[:12] or line.startswith(("——", "结束", "硬断")):
                    talk.append(line.rstrip("\n"))
                seen.notify_all()
        with seen:                                                  # 它自己关了
            ended.append(True)
            seen.notify_all()
    th = threading.Thread(target=look, daemon=True)
    th.start()

    def wait(text):
        with seen:
            if not seen.wait_for(lambda: any(text in x for x in talk) or ended, max(0.0, t0 + limit - time.monotonic())) or not any(text in x for x in talk):
                raise TimeoutError(text)

    def feed_line(x):
        talk.append(f"> {x}")
        p.stdin.write(x + "\n")
        p.stdin.flush()

    def hit():
        talk.append("（按 Ctrl+C）")
        p.send_signal(signal.SIGINT)
    try:
        wait("说吧")
        feed_line("备餐")
        wait("好，备餐")
        time.sleep(1.5)                                             # 手在动
        if which == "c":
            feed_line("重来")
            wait("好，重来")
        hit()
        if which == "b":
            feed_line("停")
        p.wait(max(0.0, t0 + limit - time.monotonic()))
    except (TimeoutError, subprocess.TimeoutExpired, BrokenPipeError) as e:
        talk.append(f"（{type(e).__name__}：{limit:.0f} 秒里没有等到，或者没有自己走，关掉它）")
        p.kill()
    p.wait()
    th.join(5)
    p.stdin.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.txt").write_text("\n".join(talk) + "\n")
    (out / "screen.txt").write_text("\n".join(lines) + "\n")
    return talk, p.returncode


def strike(chat=CHAT):
    """三次：a 手在动的时候按；b 按完紧跟着说停，没撞到要造的先后就换目录再来，最多三次；c 看到"好，重来"就按。→ 都过没有。没撞到的单列。"""
    batch.need_clean()
    needs()
    one_commit()
    rows = []
    for which in bs.STRIKES:
        for i in range(1, (TIMES if which == "b" else 1) + 1):
            out = BASE / "strike" / f"{which}{i}"
            talk, code = press_once(which, out, chat)
            hit = not (out / "session.jsonl").exists() or bs.met(which, bs.load_session(out)[0])
            fact, bad = bs.strike_check(which, out, [x for x in open(out / "screen.txt").read().splitlines() if x], code)
            rows.append({"which": which, "dir": out.name, "code": code, "met": hit, "fact": fact, "bad": bad})
            print("\n".join(talk), f"{out}：{'没有撞到要造的先后' if not hit else '过' if not bad else bad}\n", sep="\n", flush=True)
            if hit:
                break
    ok = all(r["met"] and not r["bad"] for r in rows if r["met"] or r["dir"].endswith(str(TIMES)))
    batch.write_new({BASE / "strike/report.json": dump({"passed": ok, "commit": batch.head(), "rows": rows})})
    return ok


def struck():
    """重新核一遍 strike/ 里的三次 → (每次一行, 问题)。"""
    rep, bad, rows = load_json(BASE / "strike/report.json"), [], []
    for r in rep["rows"]:
        if not r["met"]:                                            # 没撞到的单列，不算
            rows.append({**r, "bad": []})
            continue
        out = BASE / "strike" / r["dir"]
        fact, b = bs.strike_check(r["which"], out, [x for x in open(out / "screen.txt").read().splitlines() if x], r["code"])
        rows.append({**r, "fact": fact, "bad": b})
        bad += b
    if [r["which"] for r in rows if r["met"]] != list(bs.STRIKES) or not rep["passed"]:
        bad.append(f"三次没有都撞到、都过：{[(r['dir'], r['met']) for r in rows]}")
    return rows, bad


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
    x += bs.twin(rec, hs.load(Path(root) / bd.BEFORE / "replay" / t["file"]))
    return {"file": t["file"], "group": t["batch"], "steps": n, "stage": s, "bad": bad + [f"{t['file']}：{y}" for y in x], "asks": sum(q["kind"] == "ask" for q in rec["meta"]["told"])}


def one_cut(plan, root, t):
    rec, bad = load("cut", plan, t)
    step = next(int(k) for k, v in t["times"]["when"].items() if v in bd.CUTS and int(k) == (rec["meta"]["f"] + bd.CUT_WAIT if t["nth"] % 2 == 0 else min(int(q) for q, w in t["times"]["when"].items() if w.startswith("放到")) + bd.CUT_PLACE))
    word = t["times"]["when"][str(step)]
    n, step, x = bs.cut_check(rec, hs.load(BASE / "replay" / t["base"]), (step, word, WHOLE[word]))
    x += bs.twin(rec, hs.load(Path(root) / bd.BEFORE / "cut" / t["file"]))
    ok = word == bd.CUTS[t["nth"] // 2 % 4]
    return {"file": t["file"], "steps": n, "step": step, "word": word, "bad": bad + [f"插话 {t['file']}：{y}" for y in x] + ([] if ok else [f"插话 {t['file']}：插的是“{word}”"])}


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def numbers(rep, cut, session, rounds, rows, tries, hits):
    """报表里的数：另写的脚本要全都对得上。"""
    n = Counter(r["group"] for r in rep)
    stops = [h for s in session for h in s["heard"] if h["text"] in bs.STOPS]
    late = [next(e["step"] for e in s["events"] if e["kind"] == bs.STOPS[h["text"]] and e["step"] >= h["step"]) - h["step"] for s in session for h in s["heard"] if h["text"] in bs.STOPS]
    return {**{f"重放 {k}": n[k] for k in bd.GROUPS}, **{f"重放 {k} 步": sum(r["steps"] for r in rep if r["group"] == k) for k in bd.GROUPS}, "重放 不同的回合": sum(bool(r["bad"]) for r in rep), "stage 不同的步": sum(r["stage"] for r in rep), "问的次数": sum(r["asks"] for r in rep), "插话": len(cut), "插话 步": sum(r["steps"] for r in cut), "插话 不同的回合": sum(bool(r["bad"]) for r in cut),
            **{f"插“{w}”": sum(r["word"] == w for r in cut) for w in bd.CUTS}, "打字 次": len(session), "打字 走完的": sum(x[2] for x in tries), "打字 没走完的": sum(not x[2] for x in tries), "打字 句": len(rows), "打字 步": sum(s["steps"] for s in session), "停和取消": len(stops), "最多隔几步": max(late, default=0), "停住的步": int(sum(np.isin(r["mode"], ["paused", "still"]).sum() for r in rounds)), "没有回话的": sum(not any(t["word"] == h["i"] for s in session for t in s["told"]) for s in session for h in s["heard"]),
            "和上一遍不同的记录": sum(any("和上一遍不同" in b for b in r["bad"]) for r in (*rep, *cut)), "按 Ctrl+C 次": sum(r["met"] for r in hits), "按 Ctrl+C 句": sum(len(r["fact"]["听到"]) for r in hits if r["met"]), "按 Ctrl+C 步": sum(sum(r["fact"]["每轮几步"]) for r in hits if r["met"])}


def again(mine, root):
    p = subprocess.run([sys.executable, str(AGAIN), str(BASE), "--root", str(root)], capture_output=True, text=True)
    if p.returncode:
        return [f"另写的脚本出错：{p.stderr[-600:]}"]
    b = json.loads(p.stdout)
    return [f"{k}：{mine.get(k)}，另算 {b.get(k)}" for k in sorted(set(mine) | set(b)) if mine.get(k) != b.get(k)]


def verify(n_jobs=14, root="."):
    batch.need_clean()
    needs()
    plans, bad = {}, []
    for name in bd.BATCHES:
        plan = plans[name] = load_json(BASE / name / "plan.json")
        bad += [] if plan["tasks"] == json.loads(json.dumps(tasks_of(name, root))) else [f"{name}/plan.json 的清单、时刻表与设计不同"]
        there, want = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}, {t["file"] for t in plan["tasks"]}
        bad += [f"{name}：多出来或者少了 {sorted(there ^ want)[:3]}"] if there != want else []
    session, rounds = bs.load_session(BASE / "typed")
    why = load_json(BASE / "stuck/report.json")
    bad += [] if why["same"] else ["卡住的那一轮，按步号重放对不上第一遍的屏幕"]
    hits, wrong = struck()
    commits = {p["commit"] for p in plans.values()} | {s["git_commit"] for s in session} | {why["commit"]} | {c for r in hits for c in r["fact"].get("提交", ())}
    bad += ["按 Ctrl+C 的时候有没提交的改动"] if any(r["fact"].get("没有提交的改动") for r in hits) else []
    bad += [] if len(commits) == 1 and not any(s["git_dirty"] for s in session) and len({(s["ckpt_sha256"], s["ema"]) for s in session} | {(p["ckpt_sha256"], p["ema"]) for p in plans.values()}) == 1 else [f"几样不在同一个提交、同一个模型上，或者有未提交的改动：{commits}"]
    items = [("6. 齐全，同一个提交，没有未提交的改动；清单和时刻表由旧记录另推", not bad, f"{sum(len(p['tasks']) for p in plans.values())} 个记录、打字 {len(session)} 次，提交 {plans['replay']['commit'][:7]}，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    with Pool(n_jobs) as pool:
        rep, cut = pool.map(partial(one_replay, plans["replay"], root), plans["replay"]["tasks"], chunksize=2), pool.map(partial(one_cut, plans["cut"], root), plans["cut"]["tasks"], chunksize=2)
    rows, tries, talk = bs.typed_check(session, rounds)
    x, y, mine = [b for r in rep for b in r["bad"]], [b for r in cut for b in r["bad"]], None
    items += [("1. 重放：同一张时刻表走新入口，总长、每一列、采样前的历史、随机流逐位相同，报的事、锁、清单意思相同；只差写死的那几样。和上一遍的记录逐列相同", not x, "；".join(f"{GROUP[g]} {sum(r['group'] == g for r in rep)} 个 {sum(r['steps'] for r in rep if r['group'] == g):,} 步" for g in bd.GROUPS) + f"。不同 {len(x)}；stage 不同的 {sum(r['stage'] for r in rep):,} 步都在停满到退开那一段"),
              ("2. 手里拿着碗时插一句不该接的：每步逐位相同，只多一次拒绝。和上一遍的记录逐列相同", not y, f"{len(cut)} 个、{sum(r['steps'] for r in cut):,} 步，不同 {len(y)}"),
              ("4. 真的打字走一遍：三轮都各有一次从头走完，每轮最多 3 次；连同没走完的，每句话都有回话、意思对；停、取消最多隔一步生效，之后只有停住的命令；没有一句丢掉或者做两遍", not talk, f"走完 {sum(x[2] for x in tries)} 次、没走完 {sum(not x[2] for x in tries)} 次，{len(rows)} 句、{sum(s['steps'] for s in session):,} 步，问题 {len(talk)}"),
              ("7. 真的开脚本按 Ctrl+C：都自己正常结束，没有硬断；每一轮恰好一行，最后写的是退出；逐步记录、录像的帧数对得上步数；每句有回话", not wrong, "；".join(f"{r['dir']} {bs.STRIKES[r['which']]}：" + (f"每轮 {r['fact'].get('每轮几步')} 步" if r["met"] else "没有撞到要造的先后，不算") for r in hits) + f"。问题 {len(wrong)}")]
    if x or y or talk or wrong:
        return refuse(items, x + y + talk + wrong)
    mine = json.loads(json.dumps(numbers(rep, cut, session, rounds, rows, tries, hits)))
    differ = again(mine, root)
    items.append(("6. 另写的脚本从原始记录重算", not differ, f"{len(mine)} 个数，不同 {len(differ)}"))
    if differ:
        return refuse(items, differ)
    q = {n: [json.loads(z) for z in open(BASE / n / "queue.jsonl")] for n in bd.BATCHES}
    say = [[f"{r['part']}（第 {r['try']} 次）", r["word"], "—" if r["step"] is None else r["step"], "；".join(f"{a}：{c}" for a, _, c in r["told"])] for r in rows]
    text = ["# 新入口 · 乙：重放、插话、打字", "", "不是新实验，没有成功率。", "", *item_table(items), "## 打字走一遍：每轮打了几次", "", *hs.table(["剧本的第几轮", "第几次", "走完没有", "为什么重来"], [[a, b, "走完" if c else "没有", d or "—"] for a, b, c, d in tries]), "## 打字走一遍：每句话的回话", "", "方括号外的数字是第几步。", "", *hs.table(["轮", "说的", "说的时候走到第几步", "回话"], say), "完整的对话在 typed/transcript.txt。", "", "## 真的按 Ctrl+C", "", *hs.table(["哪一次", "做什么", "听到的", "回话"], [[r["dir"], bs.STRIKES[r["which"]], "、".join(r["fact"].get("听到", ())), "；".join(r["fact"].get("回话", ()))] for r in hits]), "## 第一遍卡住的那一轮，按步号重放（只查原因，不算进判断）", "", *hs.table(["", ""], [[k, v] for k, v in why["fact"].items()]), f"开销：重放 {sum(z['wall'] for z in q['replay']):.0f} 秒，插话 {sum(z['wall'] for z in q['cut']):.0f} 秒，{q['replay'][-1]['jobs']} 并发", ""]
    batch.write_new({BASE / "main/report.json": dump({"passed": True, "commit": plans["replay"]["commit"], "report_commit": batch.head(), "items": plain(items), "numbers": mine, "replay": rep, "cut": cut, "typed": rows, "tries": tries, "strike": hits, "stuck": why["fact"]}), BASE / "main/report.md": "\n".join(text)})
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
        (BASE / "stuck").mkdir()
        (BASE / "stuck/report.json").write_text(json.dumps({"same": True, "commit": commit, "fact": {"假的": "假的"}}))
        S, R, _ = syn.fake_session(syn.fake_root(), syn.FLOPS)      # 每轮头一次没做成，第二次走完
        (BASE / "typed").mkdir()
        with open(BASE / "typed/session.jsonl", "w") as f:
            f.writelines(json.dumps(dict(s, git_commit=commit, git_dirty=False, ckpt_sha256="x", ema="y"), ensure_ascii=False) + "\n" for s in S)
        for s, r in zip(S, R):
            np.savez(BASE / f"typed/round{s['round']}.npz", **r)
        fake_strikes(commit)
        for name in bd.BATCHES:                                     # "上一遍"的：同样的记录，提交号不同
            for t in {"replay": kept, "cut": cuts}[name]:
                rec = hs.load(BASE / name / t["file"])
                save(old_root / bd.BEFORE / name / t["file"], rec, git_commit="上一遍", seconds=1, pid=2)
        ok = lambda: verify(n_jobs, old_root)
        with contextlib.redirect_stdout(said):
            went = ok()
        n = sum(1 for _ in BASE.rglob("*.npz"))
        out.append((f"假批次从头走完核对（{n} 个假记录）", bool(went) and (BASE / "main/report.md").exists(), f"重放 {len(kept)}、插话 {len(cuts)}、打字 {len(S)} 次，另写的脚本重算都走通" if went else said.getvalue()[-3000:]))
        if went:
            shutil.rmtree(BASE / "main")
            caught = spoils(ok)
            out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(caught.values()), f"{len(caught)} 种，没停下的 {[k for k, v in caught.items() if not v]}：" + "、".join(caught)))
    finally:
        BASE, bd.tasks = keep, real
    return out


def fake_strikes(commit):
    """假的三次 Ctrl+C，另有一次没撞到的。"""
    from cerebel.evaluation import entry_b_quit as eq
    from cerebel.evaluation import entry_b_synth as syn
    rows = []
    for which, i, hit in (("a", 1, True), ("b", 1, False), ("b", 2, True), ("c", 1, True)):
        out = BASE / f"strike/{which}{i}"
        eq.fake_strike(syn.fake_root(), which, out, commit, hit)
        rows.append({"which": which, "dir": out.name, "code": 0, "met": bs.met(which, bs.load_session(out)[0]), "fact": {}, "bad": []})
    (BASE / "strike/report.json").write_text(json.dumps({"passed": True, "commit": commit, "rows": rows}))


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

    def line(n, f, where="typed"):
        def change():
            xs = [json.loads(x) for x in open(BASE / where / "session.jsonl")]
            f(xs[n])
            (BASE / where / "session.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs))
        return [BASE / where / "session.jsonl"], change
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
    attempt("打字：没做成的那句说成做成了", *line(0, lambda s: next(t for t in s["told"] if t["kind"] == "handback").update(text="放好了")))
    attempt("打字：少了走完的那一次", [BASE / "typed/session.jsonl"], lambda: (BASE / "typed/session.jsonl").write_text("".join(list(open(BASE / "typed/session.jsonl"))[:-1])))
    attempt("卡住的那一轮对不上", *rewrite(BASE / "stuck/report.json", lambda x: x.update(same=False)))
    attempt("打字：回的意思不对", *line(1, lambda s: next(t for t in s["told"] if t["kind"] == "hint").update(text="x")))
    attempt("重放：和上一遍差一位", *record(pick("swap"), lambda r: r["meta"].update(z0=-1.0)))
    attempt("Ctrl+C：有一句没有回话", *line(0, lambda s: s.update(told=[t for t in s["told"] if t["text"] != "好，这就停"]), "strike/b2"))
    attempt("Ctrl+C：先听到停再登记退出", *line(0, lambda s: s["heard"].insert(1, s["heard"].pop(2)), "strike/b2"))
    attempt("Ctrl+C：第二轮走了几步", *line(1, lambda s: s.update(steps=3), "strike/c1"))
    attempt("Ctrl+C：最后不是退出", *line(0, lambda s: s.update(finish="max_total_steps"), "strike/a1"))
    attempt("Ctrl+C：少一轮", [BASE / "strike/c1/session.jsonl"], lambda: (BASE / "strike/c1/session.jsonl").write_text(open(BASE / "strike/c1/session.jsonl").readline()))
    attempt("Ctrl+C：硬断了", [BASE / "strike/a1/screen.txt"], lambda: (BASE / "strike/a1/screen.txt").write_text("硬断了，这一轮没有存\n结束，记录在那儿\n"))
    attempt("Ctrl+C：录像少了", [BASE / "strike/a1/videos/round1.mp4"], lambda: shutil.copy(BASE / "strike/short.mp4", BASE / "strike/a1/videos/round1.mp4"))
    attempt("Ctrl+C：没有一次撞到", *rewrite(BASE / "strike/report.json", lambda x: x["rows"][2].update(met=False)))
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
    P = {c: sub.add_parser(c) for c in ("synth", "run", "stuck", "typed", "strike", "verify", "worker")}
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
    sys.exit(0 if (synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else typed() if a.cmd == "typed" else stuck() if a.cmd == "stuck" else strike() if a.cmd == "strike" else verify()) else 1)


if __name__ == "__main__":
    main()
