"""接回去（M）的运行入口。设计、判据、登记见 docs/gen2/rejoin.md，跑批用的数在 evaluation/rejoin_design.py；核对那边的清单从设计原文和旧记录里推（rejoin_stats.registered）。

    python scripts/gen2_rejoin.py synth        # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_rejoin.py run off      # 不换第一口的 110 局，和 L 的记录整局逐位比；有一个数不同就停
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_rejoin；下面两步都会核）
    python scripts/gen2_rejoin.py run one      # 接回去，1,100 回合
    python scripts/gen2_rejoin.py verify       # 从头核，出三关和全部报表 → main/

输出在 runs/gen2_rejoin/（--out 换目录），不覆盖已有的；对照是 F、L 的旧记录，只读，用以前、用完以后各照封存清单核一遍。两批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。核对全过以前不露成败。
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import ROOT, Config
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import batch
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import rejoin_design as rd
from cerebel.evaluation import rejoin_stats as rj
from cerebel.evaluation.batch import load_json

BASE = Path(rd.OUT)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_rejoin")
AGAIN = Path(__file__).with_name("gen2_rejoin_recount.py")
dump = lambda x: json.dumps(rj.tame(x), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def digest_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else "没有"


def sealed():
    """F 的拉回、不停、A，L 的顺着，照封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
    bad, n = [], 0
    for who, (path, many) in rd.SEALS.items():
        want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
        with Pool(8) as pool:
            got = pool.map(digest_of, want, chunksize=64)
        wrong = sum(a != b for a, b in zip(got, want.values()))
        bad += [f"{who} 的清单自己变了"] * (rd.SEAL_SHA[who] != digest_of(path)) + [f"{who} 的清单有 {len(want)} 个，应为 {many}"] * (len(want) != many) + [f"{who} 变了或者没有的 {wrong} 个"] * bool(wrong)
        n += len(want)
    return bad, n


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    needs()
    if name == "one":
        p = BASE / "off/plan.json"
        if not p.exists() or batch.missing(BASE / "off", load_json(p)["tasks"]):
            raise SystemExit("off 还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit("两批要在同一个提交上跑：现在的提交和 off 的不同")
    bad, n = sealed()
    print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    if bad:
        raise SystemExit("旧记录变了")
    if name == "one":
        if not off_same():
            raise SystemExit("不换第一口的和 L 的记录不同：不能往下跑")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": rd.DESIGN_SHA256, "tasks": rd.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name != "off" or off_same())


def off_same():
    """不换第一口的和 L 整局逐位比 → 全相同没有。每次都重新比，不存结论；只印是哪几项不同。"""
    lines, bad = [x for x in rj.registered() if not x["swap"]], []
    for x in lines:
        d = rj.whole(hs.load(BASE / x["path"]), hs.load(x[rj.FRESH]))
        bad += [f"{x['path']}：{[y for _, y in d][:5]}"] if d else []
    print(f"不换第一口：{len(lines)} 局，和 L 的记录不同的 {len(bad)} 局 {bad[:3] or ''}", flush=True)
    return not bad and len(lines) > 0


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import rejoin as rr
    from cerebel.evaluation.pause import PauseLog
    from cerebel.evaluation.stopgo import demo_starts
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    cls = {"off": rr.RejoinOff, "one": rr.Rejoin}[name]
    scene, at, demos, goals = None, None, None, [s["goal"] for s in specs]
    for t in todo:
        t0, k = time.time(), t["instr"]
        if specs[k]["task_id"] != t["scene"]:
            raise SystemExit("指令与编号、场景对不上")
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at, demos = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"], None
        if k == 4 and demos is None:                                # 起点照 L：#4 是示教切开那一刻的状态，连设施位姿一起
            demos = demo_starts(scene, kit.cfg)
        starts = demos if k == 4 else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
        if len(starts) != ad.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(starts)} 个起点，应为 {ad.STARTS}")
        init, desc, fixtures = starts[t["start"]]
        log = PauseLog(scene)
        r, full = rr.run(scene, kit, t, specs[k]["text"], goals, init, fixtures, log, cls)
        meta = dict(info, batch=name, **t, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=desc, fixtures="random" if fixtures is None else "demo", pid=os.getpid(), seconds=round(time.time() - t0, 2), **{a: b for a, b in r.items() if a not in t})
        batch.save_once(out / t["file"], {**log.arrays(meta), **full}, i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def words():
    """另拼五样要的：每条指令的向量、名字的向量。只读模型文件里存的，不建模型、不用显卡。"""
    import torch

    from cerebel.envs.libero import instruction_specs
    from cerebel.evaluation import handoff_design as hd
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    return [np.asarray(vec[s["text"]]) for s in instruction_specs()], {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def feeds_of(say, rec, t, swap):
    import torch
    torch.set_num_threads(1)
    return rj.feeds(rec, t, swap, torch.from_numpy(say[0][rec["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())


def sourced(rec, old, x, plan):
    """来源：这个文件该是哪一局，照 L 的记录自己的 meta；提交、模型。"""
    m, o = rec["meta"], old["meta"]
    want = {k: o[k] for k in ("arm", "instr", "episode", "seed", "start", "scene", "t", "file", "fixtures", "start_desc")}
    want |= {"batch": x["batch"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return [f"{k} 不对" for k, v in want.items() if m.get(k) != v]


def check_group(plans, say, lines):
    """同一个编号的几局：读记录、核来源，照 rejoin_stats.check 核到底，再数成一行。"""
    n, owed, bad, steps, O, row = Counter(), Counter(), [], Counter(), {}, {}
    for x in lines:
        for w in rj.OLD if x["swap"] else (rj.FRESH,):
            if x[w] not in O:
                O[x[w]] = hs.load(x[w])
                n["旧"] += 1
    for x in lines:
        mine = {w: O[x[w]] for w in rj.OLD if x[w] in O}
        for w in rj.OLD if x["swap"] else (rj.FRESH,):
            bad += [("旧记录配没配对", x[w], f"{w}：{y}") for y in rj.matched(mine[w], w, x, mine.get(rj.PULL))]
        old, t, p = mine[rj.FRESH], mine[rj.FRESH]["meta"]["t"], BASE / x["path"]
        owed.update({"第一口的步": rj.firsts(t) if x["swap"] else 0})
        row = None if x["swap"] else row
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        rec = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, old, x, plans[x["batch"]])]
        steps[x["batch"]] += len(rec["action_cmd"])
        times = int(rec["sampled"].sum())                           # 叫了几次模型，照逐步的记录数
        owed.update({"历史": times, "别的采样喂的": times - x["swap"]})
        got = rj.check(rec, old, mine.get(rj.FREE), x)
        n.update(got["n"])
        bad += [(rule, x["path"], y) for rule, y in got["bad"]]
        if any(rule == "长度" for rule, _ in got["bad"]):
            continue
        d, many = feeds_of(say, rec, t, x["swap"])
        n.update({k: v for k, v in many.items() if k in rj.COUNTS})
        steps.update({k: v for k, v in many.items() if k not in rj.COUNTS})
        bad += [(rule, x["path"], y) for rule, y in d]
        if x["swap"]:
            row = rj.row(x["instr"], x["episode"], rec, mine)
    return {"n": n, "owed": owed, "bad": bad, "steps": steps, "row": row}


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def recount(extra=()):
    """另写的脚本从原始记录重算 → ({数, 支, 行} 或 None, 出了什么错)。"""
    if len({rj.OLD[rj.PULL], rj.OLD[rj.FREE]}) != 1:
        return None, "拉回、不停不在同一个目录"
    try:
        p = subprocess.run([sys.executable, str(AGAIN), str(BASE), "--l", rj.OLD[rj.FRESH], "--f", rj.OLD[rj.PULL], "--a", rj.OLD[rj.NEVER], *extra], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本半小时没有跑完"
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def same_value(x, y):
    """浮点数差不到 1e-9 算一样；整数、步号、过没过、说法、无穷（写成词的）要完全一样。"""
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same_value, x, y))
    if isinstance(x, bool) or isinstance(y, bool) or not (isinstance(x, float) or isinstance(y, float)):
        return type(x) is type(y) and x == y
    return x is not None and y is not None and not isinstance(x, str) and not isinstance(y, str) and abs(x - y) < 1e-9


def differ(R, rows, got):
    """报表的每个数、逐局的每一项，和另算的比 → (不同的数, 逐局不同的, 比了几个数, 比了几局)。只说哪一项、几个，不印数值。"""
    flat = lambda x: json.loads(json.dumps(rj.tame(x)))
    a, b = flat(rj.numbers(R)), got["数"]
    nums, each, many = [f"{k}：只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：不同" for k in a if k in b and not same_value(a[k], b[k])], [], 0
    for part, x, names in zip(("支", "行"), rj.steps_of(rows), (rj.ARM_NAMES, rj.ROW_NAMES)):
        x, y = flat(x), got[part]
        each += [f"{part}：只有一边有的 {len(set(x) ^ set(y))} 局"] if set(x) != set(y) else []
        for i, name in enumerate(names):
            wrong = sum(not same_value(x[q][i], y[q][i]) for q in x if q in y)
            each += [f"{name}：{wrong} 局不同"] if wrong else []
        many += len(set(x) & set(y)) if part == "支" else 0
    return nums, each, len(a), many


def fixed(rows):
    """封的编号、那 735 个、685 个，从原始记录重新算的，和登记的逐个比 → 问题。"""
    want, bad, E = rj.ids() | {"moving": ct.ids()["moving"]}, [], rj.EXPECT
    key = lambda r: [r["instr"], r["episode"]]
    got = {w: [r for r in rows if r["sealed"] and r["what"] == w] for w in rj.EVENT} | {"moving": [r for r in rows if r["moving"]]}
    for w, g in got.items():
        bad += [f"{w}：和登记的不同"] if sorted(map(key, g)) != sorted(want[w]) or len(g) != E[w] else []
    for w in rj.EVENT:
        bad += [f"{w}：几簇"] if len({(r["instr"], r["start"]) for r in got[w]}) != E[f"{w} clusters"] else []
    three = [r for r in got["moving"] if all(r["arms"][w]["go16"] for w in (rj.FRESH, rj.PULL, rj.FREE))]
    bad += [f"{y}" for y, n, m in (("剔掉的两支掉过的几个", sum(r["out"] == "有一支掉过" and r["what"] == "put" for r in rows), E["put dropped"]), ("三支都够 16 步的几个", len(three), E["sixteen"])) if n != m]
    lack = sum(r["arms"][rj.BACK]["go"] is None for r in got["moving"])
    return bad + [f"接回去那支继续以后不够 8 步的 {lack} 个"] * bool(lack)


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:40], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


ITEMS = (                                                           # 设计第 6 节：核什么，由哪几条问题管，数了哪几样
    ("2. 到继续那一刻为止，和 L 的同一局逐位相同，采样的摘要含继续以后第一次", ("继续以前和 L 逐位相同",), ("继续以前",)),
    ("3. 第一口喂的五样，和从停点那两帧另拼的逐位相同，和停末的不同；只换这一次", ("第一口喂的",), ("第一口喂的",)),
    ("3. 第一口的命令，模型给的、实际发的，都和“不停”从停点起的逐位相同；该有几步先算好", ("第一口的命令",), ("第一口", "第一口的步")),
    ("3. 随机流：继续以后第一次，和 L、和“不停”在停点重算的那次相同；后面同一次采样的也和 L 相同", ("随机流",), ("随机流",)),
    ("4. 别的每一次采样，喂的五样和从真的历史另拼的逐位相同", ("别的采样喂的",), ("别的采样喂的",)),
    ("4. 真的历史、当前状态没有被改过：每次叫模型以前、以后当场看", ("真的历史、当前状态",), ("历史",)),
    ("5. 不换第一口的，整局和 L 的记录逐位相同", ("整局和 L 逐位相同",), ("整局",)),
    ("停法照 L：滑几步、锁在哪、停着的每一步发什么，从记录另推", ("停法",), ("停法",)),
    ("别的：坏数只在停步的占位上；每个记录自己前后对得上", ("长度", "非有限数", "采样", "自己前后"), ("坏数", "自己")),
    ("1. 旧记录是该配的那一局，停点以前和拉回逐位相同", ("旧记录配没配对",), ("旧",)))
SEALED, EACH, NUMBERS = "6. 封的编号、那 735 个、685 个：从原始记录重新算，和登记的逐个相同", "7. 另写的脚本逐局比：五支各放在哪、短多少、掉没掉、为什么用不上", "7. 另写的脚本从原始记录重算报表里的每一个数"


def verify(n_jobs=14, say=None, golden=golden_same, extra=(), save=True):
    """每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、off、one）；对照是 {rj.OLD[rj.PULL]}、{rj.OLD[rj.NEVER]}、{rj.OLD[rj.FRESH]}"
    print(where, flush=True)
    before, many_sealed = sealed()
    X, bad, plans = rj.registered(), [], {}
    if hashlib.sha256((lambda b: b[b.index("# 接回去（简称 M）".encode()):][:rd.DESIGN_BYTES])(rj.DOC.read_bytes())).hexdigest() != rd.DESIGN_SHA256:
        bad.append(("齐全", "rejoin.md", "设计原文变了"))
    if len({x["path"] for x in X}) != len(X):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in rd.BATCHES:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in X if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "两批", "不在同一个提交上"))
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words()), rj.by_id(X), chunksize=4)
    n, owed, steps = Counter(), rj.owed(X), Counter()
    for r in res:
        bad += r["bad"]
        n.update(r["n"])
        owed.update(r["owed"])
        steps.update(r["steps"])
    gold, about = golden()
    rows = [r["row"] for r in res if r["row"] != {}]
    if all(rows):
        bad += [("封的编号", "登记的", y) for y in fixed(rows)]
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    R, nums, each, many, sieve = None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0, True
    if all(rows) and not any(x[0] == "封的编号" for x in bad):
        R = rj.report(rows)
        other, x = recount(extra)
        nums, each = [x], [x]
        if other:
            nums, each, many, n["逐局"] = differ(R, rows, other)
        sieve = sum(R["count"].values()) == len(rows) == sum(x["swap"] for x in X) and all(y["short"]["n"] + y["short"]["worst"] == p["n"] and sum(p["lack"].values()) == p["n"] for p in R["places"].values() for y in p["arms"].values())
    after, _ = sealed()
    short = [f"{t}：应核 {owed[x]:,}，核了 {n[x]:,}" for x, t in rj.COUNTS.items() if owed[x] != n[x]]
    by = Counter(rule for rule, *_ in bad)
    unit = lambda c: re.search("（([^（]+)）$", rj.COUNTS[c]).group(1)
    items = [("8. 齐全：照登记的清单，每个文件一个不多一个不少；同一个提交，没有未提交的改动；模型、种子、起点、停点", not by["齐全"], f"{len(X):,} 局，提交 {plans['off']['commit'][:7]}，问题 {by['齐全']}"),
             (SEALED, not by["封的编号"] and all(rows), f"放手 {rj.EXPECT['put']}，合爪 {rj.EXPECT['grab']}，在走的 {rj.EXPECT['moving']}，三支都够 16 步的 {rj.EXPECT['sixteen']}；不对的 {by['封的编号']}")]
    items += [(t, not any(by[r] for r in rules), "，".join(f"{n[c]:,} {unit(c)}" for c in counts) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 局，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{many:,} 个数，不同 {len(nums)}"), ("7. 每一条都核全了，一局不少；没有用到的、当最差的、两边各缺的也数了，加起来等于全部", not short and sieve, f"{len(rj.COUNTS)} 样，少了的 {len(short)}"),
              ("8. golden 10 组不变", gold, about), ("1. 旧记录照封存清单没有变，用以前、用完以后各核一遍", not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", "封的编号", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in rd.BATCHES], [[t, f"{owed[x]:,}", f"{n[x]:,}"] for x, t in rj.COUNTS.items()]
    moved = [[f"停点那两帧和停末那两帧，{k} 不同的", f"{steps[f'和停末不同 {k}']:,}"] for k in rj.FED]
    data, now = plans["off"]["commit"], batch.head()
    text = ["# 接回去（M）", "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。数据在提交 {data[:7]} 上跑，核对和报表在 {now[:7]} 上。", "", "## 核对（设计第 6 节；第 9 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), "换的那一次，喂的和停末的比：", "", *hs.table(["", "几局"], moved), *rj.lines(R), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": R["ok"], "commit": data, "report_commit": now, "where": where, "items": plain(items), "counts": full, "moved": moved, "report": R, "predictions": rj.predictions(R), "read": rj.reading(R), "rows": rows}
    if save:
        out = BASE / "main"
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


# ======================================================================
# 假批次
# ======================================================================
SMALL = {100: 10, 10: 3}                                            # 故意弄错时用缩小的规模：每条 10 个，不换的每条 3 个；10 个起点，重抽 400 次


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


def fake_one(path, role, k, e, more):
    from cerebel.evaluation import rejoin_synth as syn
    save(Path(path), syn.play(role, k, e), **INFO, **more)


def seal(files, path):
    Path(path).write_text("".join(f"{digest_of(p)}  {p}\n" for p in sorted(files)))
    return len(files), digest_of(path)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：旧记录、封存 → 不换的 → 接回去 → 核对、重算、报表；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import rejoin_synth as syn
    keep, root, said = BASE, Path(root), io.StringIO()
    starts, draws = (10, 400) if small else (ad.STARTS, ct.DRAWS)
    old = {rj.FRESH: str(root / "L"), rj.PULL: str(root / "F"), rj.FREE: str(root / "F"), rj.NEVER: str(root / "A")}
    say, ok = ([syn.cs.VEC[t] for t in syn.cs.TEXTS], None), None
    patch = [mock.patch.object(ad, "STARTS", starts), mock.patch.object(ct, "DRAWS", draws), mock.patch.object(rj, "SCALE", SMALL if small else {}), mock.patch.dict(rj.OLD, old), mock.patch.object(rj, "IDS", root / "ids.json"), mock.patch.object(ct, "IDS", root / "moving.json"), *([mock.patch.object(syn, "FALLS", lambda k, e: k != 9 and e % 2 == 0)] if small else [])]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "M"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            X = rj.registered()
            files = {x[w]: (w, x["instr"], x["episode"]) for x in X for w in rj.OLD}
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.starmap(fake_one, [(p, *who, {"git_commit": "旧的", "batch": "旧的"}) for p, who in files.items()], chunksize=4)
                seals = {k: ((str(root / f"{k}.sha256"), many), sha) for k in "FLA" for many, sha in [seal([p for p in files if p.startswith(str(root / k))], root / f"{k}.sha256")]}
                stack.enter_context(mock.patch.multiple(rd, SEALS={k: v[0] for k, v in seals.items()}, SEAL_SHA={k: v[1] for k, v in seals.items()}))
                want, many = syn.registered_ids([{w: hs.load(x[w]) for w in (rj.FRESH, rj.PULL, rj.FREE)} for x in X if x["swap"]])
                rj.IDS.write_text(json.dumps({w: want[w] for w in rj.EVENT}))
                ct.IDS.write_text(json.dumps({"moving": want["moving"], "still": []}))
                stack.enter_context(mock.patch.dict(rj.EXPECT, many))
                for name in rd.BATCHES:
                    mine = [x for x in X if x["batch"] == name]
                    pool.starmap(fake_one, [(BASE / x["path"], rj.BACK if x["swap"] else syn.OFF, x["instr"], x["episode"], {"git_commit": batch.head(), "batch": name}) for x in mine], chunksize=4)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in mine], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(mine)}))
                same = off_same()
            quiet = said.getvalue()
            extra = ["--starts", str(starts), "--draws", str(draws), "--n", str(SMALL[100] if small else 100)]
            ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, **kw)
            caught = spoils(ok) if spoil else {}                    # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 三关", "## 放手：几支并列", "## 合爪：几支并列", "## 第一口的增量", "## 做成，四支并列", "## 停在哪个阶段；推盘子", "## 头 8 步补回几成", "个放手，按“不停”再过几步张爪分", "## 没有用到的局", "## 预测", "## 照第 7 节怎么读", "## 开销")
            worst = went and {w: went["report"]["places"][w]["arms"][rj.BACK]["short"]["worst"] for w in rj.EVENT}
            endless = "正无穷" in text or "负无穷" in text
            fine = same and went and all(x in text for x in heads) and len(went["predictions"]) == 12 and "做成" not in quiet and worst["put"] > 0 and many["put dropped"] > 0 and (endless or not small) and "nan" not in text.lower()
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS)) + f"；封的放手 {many['put']} 个（另剔掉两支掉过的 {many['put dropped']} 个）、合爪 {many['grab']} 个，接回去当最差的 {worst['put']}、{worst['grab']} 个，{'有' if endless else '没有'}碰到无穷的区间；跑批、逐位比的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '没有')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock

    from cerebel.evaluation import rejoin_synth as syn
    got, me, X = {}, sys.modules[__name__], rj.registered()
    full, source, ids_, same, count, nums, seal_ = "8. 齐全", "1. 旧记录是该配", "6. 封的编号", "7. 另写的脚本逐局", "7. 每一条都核全", "7. 另写的脚本从原始", "1. 旧记录照封存"
    a, b = BASE / "one/steps/C_i09_ep001.npz", BASE / "off/steps/C_i09_ep001.npz"

    def attempt(what, paths=(), change=lambda: None, patch=contextlib.nullcontext, by=""):
        """by：该抓住它的那一条，表里那一行的开头。paths：改以前先记住，试完放回去。"""
        was, said = {p: p.read_bytes() for p in paths}, io.StringIO()
        change()
        try:
            with contextlib.redirect_stdout(said), patch():
                went = ok(save=False)
        except SystemExit as x:
            went, said = False, io.StringIO(f"| 拒绝：{str(x)[:20]} | **不通过** |")
        rows = [x.split(" | ")[0][2:] for x in said.getvalue().splitlines() if x.startswith("| ") and "| **不通过** |" in x]
        got[what] = not went and any(x.startswith(by) for x in rows), [re.split("[：，；]", x)[0] for x in rows]
        for p, y in was.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(y)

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
    # 清单、来源、旧记录
    attempt("少一个回合", [a], a.unlink, by=full)
    attempt("清单少一局，文件也少", [BASE / "one/plan.json", a], lambda: (a.unlink(), rewrite(BASE / "one/plan.json", lambda x: x.update(tasks=[t for t in x["tasks"] if t["file"] != "steps/C_i09_ep001.npz"]))[1]()), by=full)
    attempt("没有提交干净", *record(a, lambda r: r["meta"].update(git_dirty=True)), by=full)
    attempt("两批不在同一个提交上", *rewrite(BASE / "off/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("arm 拿批次名换掉了", *record(a, lambda r: r["meta"].update(arm="one")), by=full)
    attempt("停点差一步", *record(a, lambda r: r["meta"].update(t=r["meta"]["t"] + 1)), by=full)
    for who, p in (("F 的不停", Path(rj.OLD[rj.FREE]) / "steps/D_i09_ep001.npz"), ("L", Path(rj.OLD[rj.FRESH]) / "steps/C_i02_ep003.npz"), ("F 的 A", Path(rj.OLD[rj.NEVER]) / "steps/A_i07_ep002.npz")):
        attempt(f"旧记录变了一个文件：{who}", *record(p, lambda r: r["meta"].update(别的=1)), by=seal_)
    attempt("封存清单被换掉", [Path(rd.SEALS["L"][0])], lambda: Path(rd.SEALS["L"][0]).write_text(Path(rd.SEALS["L"][0]).read_text() + "\n"), by=seal_)
    # 配对
    one_ = rj.one

    def wrong(change):
        return lambda: mock.patch.object(rj, "one", lambda *z: (lambda x: change(x) if x["swap"] else x)(one_(*z)))
    nxt = lambda p: re.sub(r"ep(\d+)", lambda m: f"ep{(int(m.group(1)) + 1) % 10:03d}", p)

    @contextlib.contextmanager
    def blind(how):
        with how(), mock.patch.object(rj, "matched", lambda *z: []):
            yield
    for w in rj.OLD:
        attempt(f"配对配错了编号：{w}", patch=wrong(lambda x, w=w: dict(x, **{w: nxt(x[w])})), by=source)
    swapped = {"不停拿成了拉回": lambda x: dict(x, **{rj.FREE: x[rj.PULL]}), "不停拿成了没停过的": lambda x: dict(x, **{rj.FREE: x[rj.NEVER]}), "顺着拿成了拉回": lambda x: dict(x, **{rj.FRESH: x[rj.PULL]}), "拉回拿成了顺着": lambda x: dict(x, **{rj.PULL: x[rj.FRESH]})}
    for name, f in swapped.items():
        attempt(f"拿错了对照：{name}", patch=wrong(f), by=source)
    attempt("配对配错了编号：没停过，核来源的也没看出来", patch=lambda: blind(wrong(lambda x: dict(x, **{rj.NEVER: nxt(x[rj.NEVER])}))), by=same)
    attempt("拿错了对照：不停拿成了拉回，核来源的也没看出来", patch=lambda: blind(wrong(swapped["不停拿成了拉回"])), by="3. 第一口的命令")
    # 封的编号
    real_row = rj.row

    def rowed(change):
        return lambda: mock.patch.object(rj, "row", lambda k, e, new, old: change(real_row(k, e, new, old), {rj.BACK: new, **old}))

    def drop_dropped(r, recs):
        return dict(r, sealed=True, out="封的") if r["out"] == "有一支掉过" else r
    attempt("登记的编号少了一个", *rewrite(rj.IDS, lambda x: x["put"].pop()), by=ids_)
    attempt("登记的编号换了一个", *rewrite(rj.IDS, lambda x: x["grab"].__setitem__(0, [8, 77])), by=ids_)
    attempt("封的编号多剔了：线弄成 5 毫米", patch=lambda: mock.patch.object(rj, "LEVEL", 5.0), by=ids_)
    attempt("封的编号少剔了：线弄成 0", patch=lambda: mock.patch.object(rj, "LEVEL", 0.0), by=ids_)
    attempt("封的编号少剔了：掉过的没有剔", patch=rowed(drop_dropped), by=ids_)
    attempt("封的编号按新结果又筛了一遍", patch=rowed(syn._sieve), by=ids_)
    attempt("L 那 735 个换了一个", *rewrite(ct.IDS, lambda x: x["moving"].__setitem__(0, [8, 77])), by=ids_)
    # 少核了
    real_check, real_feeds = rj.check, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(rj, "check", lambda rec, old, free, x: (lambda y: dict(y, n=Counter()) if x["instr"] == 7 else y)(real_check(rec, old, free, x))), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, rec, t, swap: ([], Counter()) if rec["meta"]["episode"] == 3 else real_feeds(say, rec, t, swap)), by=count)
    attempt("一局里有一处不过，后面的也要核完", *record(a, lambda r: (r["state_obj_pos"].__setitem__((0, 1, 0), 0.5), r["meta"]["feeds"][-1].update(proprio="x"))), by="4. 别的每一次采样")
    # 记录里弄错的，在整批里也要停下
    attempt("第一口的命令差末位", *record(a, lambda r: r["action_cmd"].__setitem__((r["meta"]["t"] + rj.HOLD + 2, 0), np.nextafter(r["action_cmd"][r["meta"]["t"] + rj.HOLD + 2, 0], 9))), by="3. 第一口的命令")
    attempt("第一口喂的朝向差末位", *record(a, lambda r: r["fed_objects"].__setitem__((1, 2, 4), np.nextafter(r["fed_objects"][1, 2, 4], np.float32(9)))), by="3. 第一口喂的")
    attempt("叫模型以后真的历史变了", *record(a, lambda r: r["meta"]["feeds"][-1].update({"hist after": "x"})), by="4. 真的历史")
    attempt("不换的那批有一局差末位", *record(b, lambda r: r["state_eef_pos"].__setitem__((-1, 0), np.nextafter(r["state_eef_pos"][-1, 0], 9))), by="5. 不换第一口的")
    # 数法：核对记录看不出来，靠另写的脚本
    for name, f in (("方向反了", syn._flip("short")), ("方向用了停以后的", syn._along(lambda P, t: P[t + 3] - P[t])), ("左右反了", syn._flip("side")), ("位置取成执行以后的", syn._late_spot)):
        attempt(name, patch=rowed(f), by=same)
    table = {n: p for n, p in syn.COUNT_FAULTS}
    for name in ("最差的被删掉了", "最差的只在一头当最差", "最差的罚了两次", "碰到无穷变成空的", "无穷被当成空扔掉", "第一关、第二关的线对调", "重抽表用错了维"):
        attempt(name, patch=table[name], by=nums)
    attempt("判据判反了", patch=lambda: mock.patch.object(rj, "inside", lambda ci, size, real=rj.inside: not real(ci, size)), by=nums)
    attempt("做成的差只算了 10 条", patch=lambda: mock.patch.object(ct, "gap", lambda rows, cells, pick, real=ct.gap: real(rows, dict(list(cells.items())[1:]), pick)), by=nums)
    attempt("四组的边差一步", patch=lambda: mock.patch.object(rj, "GROUPS", ((0, 9), (9, 17), (17, 25), (25, 10 ** 9))), by=nums)
    attempt("第 16 步错拿成第 15 步", patch=lambda: mock.patch.object(rj, "SIXTEEN", 15), by=same)
    # 一局的一项、一个数差一点：主程序这边、另写的那边各来一次
    real_recount, arm = recount, f"{rj.BACK} #9 1"

    def told(f):
        def g(*z):
            x, y = real_recount(*z)
            f(x)
            return x, y
        return lambda: mock.patch.object(me, "recount", g)

    def mine(key, how):
        def f(r, recs):
            if (r["instr"], r["episode"]) == (9, 1):
                r["arms"][rj.BACK][key] = how(r["arms"][rj.BACK][key])
            return r
        return rowed(f)
    plus = lambda v: 1 if v is None else v + 1
    attempt("主程序里一局的再过几步加 1", patch=mine("wait", plus), by=same)
    attempt("重算里一局的再过几步加 1", patch=told(lambda x: x["支"][arm].__setitem__(6, plus(x["支"][arm][6]))), by=same)
    attempt("主程序里一局掉没掉反了", patch=mine("drop", lambda v: not v), by=same)
    attempt("重算里一局第 8 步的位置差 1e-6 米", patch=told(lambda x: x["支"][arm][3].__setitem__(0, x["支"][arm][3][0] + 1e-6)), by=same)
    attempt("重算里少给一局", patch=told(lambda x: x["支"].popitem()), by=same)
    attempt("重算里报表的一个数差 1e-6", patch=told(lambda x: x["数"].update({"M back ratio": x["数"]["M back ratio"] + 1e-6})), by=nums)
    ends = lambda x: next(k for k, v in x["数"].items() if v in ("正无穷", "负无穷"))
    attempt("重算里的无穷写成了空", patch=told(lambda x: x["数"].update({ends(x): None})), by=nums)
    attempt("重算里的正无穷、负无穷写反了", patch=told(lambda x: x["数"].update({ends(x): {"正无穷": "负无穷", "负无穷": "正无穷"}[x["数"][ends(x)]]})), by=nums)
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    if len({x["path"] for x in X}) != len(X):
        got["清单有重的"] = False, []
    return got


def synth():
    from cerebel.evaluation import rejoin_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# M：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=rd.OUT)
    parsers["run"].add_argument("batch", choices=rd.BATCHES)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["worker"].add_argument("batch", choices=rd.BATCHES)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (run(a.batch, a.jobs) if a.cmd == "run" else verify() if a.cmd == "verify" else synth()) else 1)


if __name__ == "__main__":
    main()
