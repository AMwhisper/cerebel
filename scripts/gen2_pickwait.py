"""拿起、停住、等我说放哪儿 · 三关的运行入口（设计、种子、门槛见 docs/gen2/pick_wait.md；写死的数在 evaluation/pickwait_design.py）。

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/gen2_pickwait.py text      # 离线算"pick up the bowl"的向量：先重算原来 11 句，和旧表逐位相同才算新句 → text/
    python scripts/gen2_pickwait.py gate1          # 第一关：合成检查，不开仿真 → gate1/
    python scripts/gen2_pickwait.py teach          # 教一张卡片、一个口令，存盘，念一遍 → system/
    python scripts/gen2_pickwait.py run b2         # 第 6 节第 1 条：B2 的 30 回合；第一关没过就拒绝
    python scripts/gen2_pickwait.py verify b2      # 到报完成为止与 B2 逐位比；停下的 20 步与"接着跑"的配对 → b2/report.json
    python scripts/gen2_pickwait.py run memory     # 第 6 节第 6 条：A 第三关抽 25 回合重跑
    python scripts/gen2_pickwait.py verify memory  # 与旧记录逐位比 → memory/report.json
    python scripts/gen2_pickwait.py run wait       # 第二关 2,400 回合；上面两样没过就拒绝
    python scripts/gen2_pickwait.py verify wait    # 先核齐全、前缀、噪声、停住的命令，有一条不过就停、不看成败；都过了才算分、出表 → wait/report.json
    python scripts/gen2_pickwait.py run card       # 第三关 150 回合；第二关没过线就拒绝
    python scripts/gen2_pickwait.py verify card    # 与第二关同编号、同去向、等 4 秒的那一格从头到尾逐位比 → card/report.json

输出在 runs/gen2_pickwait/，不覆盖已有的；跑批的办法见 evaluation/batch.py。
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import memory_design as md
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_report as pr
from cerebel.evaluation import pickwait_stats as ps
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import NAMES, SOURCES, TEXT

BASE, OLD_B2, OLD_MEMORY = Path("runs/gen2_pickwait"), Path("runs/gen2_redirect/b2/steps"), Path("runs/gen2_memory")
NEEDS = {"b2": ("gate1/gate1.json",), "memory": ("gate1/gate1.json",), "wait": ("b2/report.json", "memory/report.json"), "card": ("wait/report.json",)}
WHAT = {"gate1/gate1.json": "第一关", "b2/report.json": "与 B2 的核对", "memory/report.json": "A 的回归", "wait/report.json": "第二关"}
MEMORY_SKIP = ("git_commit", "git_dirty", "batch", "seconds", "pid")      # A 的回归不比的：提交号、批次名、耗时、进程号
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def file_sha(p):
    from cerebel.provenance import sha256_file
    return sha256_file(p)


def needs(name):
    for path in NEEDS[name]:
        p = BASE / path
        if not p.exists() or not load_json(p)["passed"]:
            raise SystemExit(f"{WHAT[path]}还没有过，不能往下跑")
        if not batch.same_code(load_json(p)["commit"]):
            raise SystemExit(f"{WHAT[path]}之后改过代码：先重做")


# ======================================================================
# 新句的语言向量、第一关、教
# ======================================================================
def text():
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise SystemExit("要设 HF_HUB_OFFLINE=1 和 TRANSFORMERS_OFFLINE=1：只用本机的缓存")
    batch.need_clean()
    import importlib.util

    import torch
    from transformers import CLIPModel, CLIPTokenizer

    from cerebel.config import Config
    from cerebel.data.libero_goal import EMBEDDINGS_PATH
    if (BASE / "text").exists():
        raise SystemExit(f"{BASE / 'text'} 已存在，不覆盖")
    spec = importlib.util.spec_from_file_location("encode_instructions", ROOT / "scripts/encode_instructions.py")
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    old = torch.load(EMBEDDINGS_PATH, map_location="cpu", weights_only=True)
    tok, model = CLIPTokenizer.from_pretrained(old["model"]), CLIPModel.from_pretrained(old["model"]).eval()
    texts = enc.training_instructions(Config())
    E = enc.encode(texts, tok, model)
    same = [t in old["train"] and torch.equal(E[i], old["train"][t]) for i, t in enumerate(texts)]
    print(f"原来 {len(texts)} 句重算：与旧表逐位相同的 {sum(same)} 句")
    if not all(same) or len(texts) != 11 or set(texts) != set(old["train"]):
        print("和旧表不同：停，没有算新句")
        return False
    v = enc.encode([pd.NEW], tok, model)[0]
    near = sorted(((float(v @ E[i]), t) for i, t in enumerate(texts)), reverse=True)
    (BASE / "text").mkdir(parents=True)
    torch.save({"model": old["model"], "text": pd.NEW, "vec": v}, BASE / "text/new.pt")
    batch.write_new({BASE / "text/text.json": dump({"passed": True, "commit": batch.head(), "model": old["model"], "text": pd.NEW, "sha256": file_sha(BASE / "text/new.pt"), "old_table_sha256": file_sha(EMBEDDINGS_PATH), "old_same": len(texts), "cosine": near})})
    print(f"“{pd.NEW}”最近的两句：" + "，".join(f"{t} {c:.3f}" for c, t in near[:2]))
    return True


def new_vec():
    import torch
    info = load_json(BASE / "text/text.json")
    if file_sha(BASE / "text/new.pt") != info["sha256"]:
        raise SystemExit("新句的向量文件变了")
    d = torch.load(BASE / "text/new.pt", map_location="cpu", weights_only=True)
    if d["text"] != pd.NEW:
        raise SystemExit("向量不是这一句的")
    return d["vec"]


def gate1():
    import tempfile

    from cerebel.evaluation import pickwait_synth
    batch.need_clean()
    with tempfile.TemporaryDirectory() as d:
        items = pickwait_synth.items(d)
    ok = all(x for _, x, _ in items)
    lines = ["# 第一关：合成检查", "", *item_table(items)]
    batch.write_new({BASE / "gate1/gate1.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "gate1/gate1.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


def teach():
    """只在这个进程里写；第三关的进程只从磁盘读。"""
    from cerebel.evaluation.pickwait_synth import teach as write
    from cerebel.runtime.cards import CardStore
    batch.need_clean()
    root = BASE / "system"
    if root.exists():
        raise SystemExit(f"{root} 已存在，不覆盖")
    up, cards = write(root)
    said = CardStore(cards).say(pd.SKILL)
    batch.write_new({root / "teach.json": dump({"passed": True, "pid": os.getpid(), "time": time.strftime("%F %T"), "commit": batch.head(), "sha256": {"upper": file_sha(up), pd.SKILL: file_sha(cards / f"{pd.SKILL}.json")}, "said": said})})
    print(f"{said}\n教完存盘，进程 {os.getpid()} 退出")
    return True


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    needs(name)
    plan = {"design_sha256": pd.DESIGN_SHA256, "tasks": pd.tasks(name)}
    if name == "wait":
        new_vec()
        plan["text_sha256"] = load_json(BASE / "text/text.json")["sha256"]
    if name == "card":
        plan["memory"] = load_json(BASE / "system/teach.json")["sha256"]
    if name == "memory":
        plan["systems"] = load_json(OLD_MEMORY / "systems/teach.json")["sha256"]
    return batch.launch(__file__, BASE / name, name, plan, n_jobs)


def worker(name, i, n):
    needs(name)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import memory_run as mr
    from cerebel.evaluation import pickwait as pw
    from cerebel.policies.loading import weights_digest
    out = BASE / name
    mine = sorted(load_json(out / "plan.json")["tasks"], key=lambda t: t["scene"])[i::n]
    todo = [t for t in mine if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != TEXT[k] for k in SOURCES) or (specs[8]["text"], specs[8]["goal"]) != (pd.STOVE, pd.STOVE_GOAL):
        raise SystemExit("指令与编号对不上")
    if any(t.get("carrier") == "new" for t in todo):
        old, vec = kit.encode, new_vec()
        kit.encode = lambda t: vec if t == pd.NEW else old(t)
    taught = {"card": BASE / "system/teach.json", "memory": OLD_MEMORY / "systems/teach.json"}.get(name)
    if taught and load_json(taught)["pid"] == os.getpid():
        raise SystemExit("教和用应当是两个进程")
    scene, key = None, None
    for t in todo:
        if key != t["scene"]:
            if scene is not None:
                scene.close()
            key = t["scene"]
            scene = LiberoGoalScene(specs[key]["task_id"], substeps=True)
            if len(scene.init_states) != pd.STARTS:
                raise SystemExit(f"官方起点有 {len(scene.init_states)} 个")
        t0, init = time.time(), scene.init_states[t["start"]]
        if name == "memory":
            log, root = mr.MemoryLog(scene, kit.goals), OLD_MEMORY / "systems" / t["system"]
            r = mr.run_memory(scene, kit, root / "upper.json", root / "cards", t["say"], t["seed"], init, log)
        else:
            log = pw.PickLog(scene, pd.STOVE_GOAL)
            r = pw.run_pickwait(scene, kit, t, init, log, (BASE / "system/upper.json", BASE / "system/cards") if t["card"] else None)
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)      # 核对之前不看成败
    scene.close()
    if file_sha(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def records(name, plan, tasks, check=ps.self_check):
    """读这些回合并逐个核：在不在、来源信息、模型校验值前后、自己前后对不对得上。→ ({文件: 记录}, 问题)。"""
    out, recs, bad = BASE / name, {}, []
    for t in tasks:
        if not (out / t["file"]).exists():
            bad.append(f"{t['file']} 没有")
            continue
        rec = hs.load(out / t["file"])
        want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name}
        bad += [f"{t['file']}：{k} = {rec['meta'][k]}，应为 {v}" for k, v in want.items() if rec["meta"][k] != v]
        bad += [f"{t['file']}：{x}" for x in (check(rec) if check else [])]
        recs[t["file"]] = rec
    return recs, bad


def plan_of(name):
    plan = load_json(BASE / name / "plan.json")
    return plan, [] if plan["tasks"] == json.loads(json.dumps(pd.tasks(name))) else ["plan.json 的清单与设计不同"]


def cost(name, n, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return f"开销：{n} 回合、{steps:,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB"


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def write(name, plan, items, lines, **more):
    batch.write_new({BASE / name / "report.json": dump({"commit": plan["commit"], "report_commit": batch.head(), "items": plain(items), **more}), BASE / name / "report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))


def after_done(rec, r, k):
    """报完成之后 20 步：放稳、碗升高多少（毫米）、第 20 步手碰没碰着碗、谓词还在不在。"""
    z, t = rs.bowl(rec)[:, 2], rs.touch(rec)
    return {"stable": bool(rs.stable(rec, r, k)), "up": 1000 * float((z[r:r + 21] - z[r]).max()), "hand": bool(t["hand"][r + 19]), "pred": bool(rec[f"pred{k}"][r + 19])}


def verify_b2(n_jobs=1):
    batch.need_clean()
    plan, bad = plan_of("b2")
    recs, x = records("b2", plan, plan["tasks"])
    bad += x
    items = [("齐全与自洽：触发、窗口、停点、计数、采样、停住的命令从逐步记录重算相同", not bad, f"{len(recs)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    diff, steps, rows, none = [], 0, [], Counter()
    for f, rec in recs.items():
        m = rec["meta"]
        old = hs.load(OLD_B2 / f"1_H{m['target']}_ep{m['episode']:03d}.npz")
        n, d = ps.against_b2(rec, old)
        steps += n
        diff += [f"{f} 到第 {n} 步：{d}"] if d else []
        r = ps.reported(m)
        none[m["finish"]] += 1
        if r and not d:
            rows.append((m["target"], m["episode"], after_done(rec, r, m["target"]), after_done(old, r, m["target"])))
    items.append(("到报完成为止，与 B2 的旧记录逐位相同（没拿起来的比到结束）", not diff, f"{len(recs)} 回合、{steps:,} 步，不同 {len(diff)}"))
    if diff:
        return refuse(items, diff)
    head = ["去向", "配对数", "放稳：停住 / 接着跑", "只有停住放稳 / 只有接着跑放稳", "第 20 步手碰着碗：停住 / 接着跑", "碗升高 5 毫米以上：停住 / 接着跑", "碗最多升高（毫米）：停住", "接着跑"]
    body = []
    for k in SOURCES:
        x = [(a, b) for t, _, a, b in rows if t == k]
        num = lambda f: f"{sum(f(a) for a, _ in x)} / {sum(f(b) for _, b in x)}"
        body.append([NAMES[k], len(x), num(lambda v: v["stable"]), f"{sum(a['stable'] and not b['stable'] for a, b in x)} / {sum(b['stable'] and not a['stable'] for a, b in x)}", num(lambda v: v["hand"]), num(lambda v: v["up"] > 5), hs.spread([a["up"] for a, _ in x], "{:.1f}"), hs.spread([b["up"] for _, b in x], "{:.1f}")])
    lines = ["# 第 6 节第 1 条：与 B2 逐位相同", "", *item_table(items), "怎么结束的：" + "，".join(f"{k} {v}" for k, v in none.items()), "", "报完成以后：停住 20 步，与旧记录里接着跑的 20 步配对。只作小样本诊断：", "", *hs.table(head, body), cost("b2", len(recs), sum(r["meta"]["steps"] for r in recs.values()))]
    write("b2", plan, items, lines, passed=True, pairs=[{"target": k, "episode": e, "stop": a, "ran": b} for k, e, a, b in rows])
    return True


def verify_memory(n_jobs=1):
    batch.need_clean()
    from cerebel.evaluation import memory_stats as ms
    plan, bad = plan_of("memory")
    recs, x = records("memory", plan, plan["tasks"], ms.self_check)
    teach_, diff, steps = load_json(OLD_MEMORY / "systems/teach.json"), [], 0
    bad += x + [f"{f}：口令文件或卡片的校验值" for f, r in recs.items() if r["meta"]["memory"] != teach_["sha256"][r["meta"]["system"]] or not r["meta"]["memory_same"] or r["meta"]["pid"] == teach_["pid"]]
    for f, rec in recs.items():
        old, T = hs.load(OLD_MEMORY / "memory" / f), rec["meta"]["steps"]
        keys = [k for k in old if k != "meta" and not k.startswith("contact_")]
        d = [k for k in keys if k not in rec or not hs.same(rec[k], old[k])] + ([] if set(rec) == set(old) and hs.contacts(rec, T) == hs.contacts(old, T) else ["接触"])
        d += [f"meta.{k}" for k in old["meta"] if k not in MEMORY_SKIP and rec["meta"].get(k) != old["meta"][k]]
        steps += T
        diff += [f"{f}：{d}"] if d else []
    kinds = Counter(r["meta"]["report"]["info"]["why"] if r["meta"]["report"] else "没轮到说口令" for r in recs.values())
    items = [("齐全与自洽，模型和记忆文件的校验值不变", not bad, f"{len(recs)} 个记录，问题 {len(bad)}"), ("与 A 第三关的旧记录逐位相同：状态、命令、接触、谓词、事件、下达、决定", not diff, f"{len(recs)} 回合、{steps:,} 步，不同 {len(diff)}；停因 {dict(kinds)}")]
    if bad or diff:
        return refuse(items, bad + diff)
    write("memory", plan, items, ["# 第 6 节第 6 条：A 的回归", "", *item_table(items), "比过的回合：" + "、".join(f"{md.NAMES[t['system']]} {t['episode']}" + {"mem": "", "lost": "（旧 C2，丢了停下）", "pre": "（先做好一件）"}[t["group"]] for t in plan["tasks"]), "", cost("memory", len(recs), steps)], passed=True)
    return True


def wait_check(plan, i):
    """第 i 号的 12 个记录：齐全、自洽、前缀、噪声、停住的命令。不看成败。"""
    recs, bad = records("wait", plan, [t for t in plan["tasks"] if t["episode"] == i])
    if bad:
        return {"bad": bad, "n": len(recs)}
    R = {(r["meta"]["carrier"], r["meta"]["wait"], r["meta"]["target"]): r for r in recs.values()}
    X = {c: ps.replay(r) for c, r in R.items()}
    wrong, n = [], Counter()
    one = R[pd.CELLS[0]]
    for c, r in R.items():                                          # 起点、设施、夹爪初态
        n["start"] += 1
        same = all(hs.same(r[k][:1], one[k][:1]) for k in hs.STATE_KEYS) and all(r[k].tolist() == one[k].tolist() for k in hs.WHOLE_KEYS)
        wrong += [] if same else [f"{i} 号 {c}：初态或设施不同"]
    for car in pd.CARRIERS:                                         # 前缀：都和等得最久的那一个比
        cells = [c for c in pd.CELLS if c[0] == car]
        ref = max(cells, key=lambda c: c[1])
        a, xa = R[ref], X[ref]
        for c in cells:
            if c == ref:
                continue
            b, xb = R[c], X[c]
            m = min(b["meta"]["steps"], a["meta"]["steps"], xb["f"] + c[1] if xb["f"] else 300)
            d = hs.prefix_diff(b, a, m, ps.EXTRA) + ([] if ps.shared(b["meta"], m) == ps.shared(a["meta"], m) else ["采样"]) + ([] if xa["f"] == xb["f"] else ["触发步"])
            early = lambda x: (x["window"], x["end"]) if x["window"] in ("first", "middle") and x["end"] <= xb["f"] + c[1] else None
            d += [] if xb["f"] is None or early(xa) == early(xb) else ["首窗、中途拦下的步"]
            n["pre"], n["steps"] = n["pre"] + 1, n["steps"] + m
            wrong += [f"{i} 号 {c} 对 {ref}，到第 {m} 步：{d}"] if d else []
    for part, (lo, hi) in {"放": ("said", "second"), "开炉子": ("second", None)}.items():      # 后段噪声：同一编号，不论等多久、去哪、哪种载体，按动作块对应
        v = {c: ps.noise(R[c]["meta"], X[c][lo], X[c][hi] if hi else None) for c in R if X[c][lo] is not None}
        v = {c: x for c, x in v.items() if x}
        if v:
            m = max(map(len, v.values()))
            long = next(x for x in v.values() if len(x) == m)
            n[f"noise_{lo}"] += sum(map(len, v.values()))
            wrong += [f"{i} 号 {c}：{part}那一段的随机流对不上" for c, x in v.items() if x != long[:len(x)]]
    first = {c: r["meta"]["samples"][0]["noise"] for c, r in R.items()}
    wrong += [] if len(set(first.values())) == 1 else [f"{i} 号：拿起的第一块随机流不同"]
    for c, r in R.items():
        k, gap = ps.hold_gap(r)
        n["hold"] += k
        n["gap"] = max(n["gap"], gap)
        carry = (r["stage"] == 1) | ((r["stage"] == 0) & (r["hold"] == 1))
        wrong += [f"{i} 号 {c}：停住时采了样，或者手里有碗时移了位"] if (r["sampled"] & (r["hold"] != 0)).any() or (r["phase"][carry] >= 0).any() else []
    return {"bad": [], "n": len(recs), "total": sum(r["meta"]["steps"] for r in recs.values()), "count": dict(n), "wrong": wrong}


def wait_rows(plan, i):
    return [ps.row_of(hs.load(BASE / "wait" / t["file"])) for t in plan["tasks"] if t["episode"] == i]


def verify_wait(n_jobs=16):
    batch.need_clean()                                              # 报表代码也要是提交过的
    plan, bad = plan_of("wait")
    todo = range(pd.N)
    pool = None if n_jobs == 1 else Pool(n_jobs)
    each = lambda f: list(map(partial(f, plan), todo)) if pool is None else pool.map(partial(f, plan), todo, chunksize=2)
    got = each(wait_check)
    bad += [x for g in got for x in g["bad"]]
    items = [("齐全与自洽：触发、三个窗口、停点、计数、采样、观测历史从逐步记录重算相同", not bad, f"{sum(g['n'] for g in got)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    wrong, n = [x for g in got for x in g["wrong"]], Counter()
    for g in got:
        n.update({k: v for k, v in g["count"].items() if k != "gap"})
    gap = max(g["count"]["gap"] for g in got)
    has = lambda *w: any(any(y in x for y in w) for x in wrong)
    items += [("同编号 12 格的初态和设施相同", not has("初态"), f"{n['start']:,} 个记录"), ("2. 同一载体到停住逐位相同；等得久的与等得短的在共同等的那一段逐位相同", not has("对 ("), f"{n['pre']:,} 对、{n['steps']:,} 步"),
              ("3. 停住的命令与另写的程序重算相同；停住时没有采样；手里有碗时没有移位", not has("停住时") and gap < 1e-9, f"{n['hold']:,} 步，最大差 {gap:.1e}"), ("4. 同一编号，等多久都用同样的后段噪声", not has("随机流"), f"放 {n['noise_said']:,} 块，开炉子 {n['noise_second']:,} 块")]
    if not all(ok for _, ok, _ in items):
        return refuse(items, wrong)
    rows = sorted((r for g in each(wait_rows) for r in g), key=lambda r: (pd.CELLS.index((r["carrier"], r["wait"], r["target"])), r["episode"]))
    rep = pr.report(rows)
    lines = ["# 第二关：明说，不用卡片", "", *item_table(items), *pr.lines(rep), cost("wait", len(rows), sum(g["total"] for g in got))]
    write("wait", plan, items, lines, passed=rep["gate"]["passed"], **rep, rows=rows)
    return True


def card_check(plan, t):
    recs, bad = records("card", plan, [t])
    if bad:
        return {"bad": bad, "steps": 0, "diff": [], "finish": None}
    rec = recs[t["file"]]
    m, other = rec["meta"], hs.load(BASE / "wait" / t["file"].replace("card/", "steps/"))
    bad += [] if m["memory"] == plan["memory"] and m["memory_same"] and m["pid"] != load_json(BASE / "system/teach.json")["pid"] else [f"{t['file']}：记忆文件的校验值，或教和用是同一个进程"]
    n, d = ps.whole_diff(rec, other)
    said = [x[1] for x in m["issued"]]
    d += [] if said == [pd.PICK, TEXT[t["target"]], pd.STOVE][:len(said)] and len([c for c in m["commands"] if c["kind"] == "instruct"]) == min(len(said), 2) else ["下达的先后"]
    return {"bad": bad, "steps": n, "diff": [f"{t['file']}：{d}"] if d else [], "finish": m["finish"]}


def verify_card(n_jobs=16):
    batch.need_clean()
    plan, bad = plan_of("card")
    pool = None if n_jobs == 1 else Pool(n_jobs)
    got = list(map(partial(card_check, plan), plan["tasks"])) if pool is None else pool.map(partial(card_check, plan), plan["tasks"])
    bad += [x for g in got for x in g["bad"]]
    diff, steps = [x for g in got for x in g["diff"]], sum(g["steps"] for g in got)
    items = [("齐全与自洽；口令和卡片的校验值就是教的那一份，教和用不是同一个进程", not bad, f"{len(got)} 个记录，问题 {len(bad)}"), ("5. 从头到尾与第二关同编号、同去向、等 4 秒的那一格逐位相同，提前停下的也一样", not diff, f"{len(got)} 回合、{steps:,} 步，不同 {len(diff)}")]
    if bad or diff:
        return refuse(items, bad + diff)
    lines = ["# 第三关：照卡片做", "", *item_table(items), "怎么结束的：" + "，".join(f"{k} {v}" for k, v in Counter(g["finish"] for g in got).items()), "", "```", load_json(BASE / "system/teach.json")["said"], "```", "", cost("card", len(got), steps)]
    write("card", plan, items, lines, passed=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("text", "gate1", "teach"):
        sub.add_parser(c)
    for c in ("run", "worker", "verify"):
        p = sub.add_parser(c)
        p.add_argument("batch", choices=tuple(NEEDS))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        if c == "run":
            p.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    ok = {"text": text, "gate1": gate1, "teach": teach}[a.cmd]() if a.cmd in ("text", "gate1", "teach") else run(a.batch, a.jobs) if a.cmd == "run" else {"b2": verify_b2, "memory": verify_memory, "wait": verify_wait, "card": verify_card}[a.batch]()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
