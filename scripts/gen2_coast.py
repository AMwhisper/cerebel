"""顺着停（L）的运行入口。设计、判据、登记见 docs/gen2/coast.md，跑批用的数在 evaluation/coast_design.py；核对那边的清单从设计原文和旧记录里推（coast_stats.registered）。

    python scripts/gen2_coast.py synth         # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_coast.py run off       # 开关关着的 134 局（off/F、off/K），和旧记录逐位比；有一个数不同就停
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_coast；下面几步都会核）
    python scripts/gen2_coast.py run one       # 甲，1,100 回合
    python scripts/gen2_coast.py verify one    # 核甲，出甲一、甲二 → one_report/
    python scripts/gen2_coast.py run two       # 乙，3,200 回合；先把甲重新核一遍，两条都过才跑
    python scripts/gen2_coast.py verify all    # 甲、乙从头核，出全部报表 → main/

输出在 runs/gen2_coast/（--out 换目录），不覆盖已有的；对照是 F、K、J 的旧记录，只读，用以前、用完以后各照封存清单核一遍。几批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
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
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import coast_design as cd
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.batch import load_json

BASE = Path(cd.OUT)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_coast")
AGAIN = Path(__file__).with_name("gen2_coast_recount.py")
STAGES = {"off": ("off/F", "off/K"), "one": ("one",), "two": ("two",)}      # 每一步跑哪几批
AFTER = {"off": (), "one": ("off/F", "off/K"), "two": ("off/F", "off/K", "one")}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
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
    """F、K、J 三份旧记录照封存清单逐个核，清单自己也核 → (问题, 几个文件)。"""
    bad, n = [], 0
    for who, (path, many) in cd.SEALS.items():
        want = {line[66:].strip(): line[:64] for line in Path(path).read_text().splitlines()}
        with Pool(8) as pool:
            got = pool.map(digest_of, want, chunksize=64)
        wrong = sum(a != b for a, b in zip(got, want.values()))
        bad += [f"{who} 的清单自己变了"] * (cd.SEAL_SHA[who] != digest_of(path)) + [f"{who} 的清单有 {len(want)} 个，应为 {many}"] * (len(want) != many) + [f"{who} 变了或者没有的 {wrong} 个"] * bool(wrong)
        n += len(want)
    return bad, n


# ======================================================================
# 运行
# ======================================================================
def run(stage, n_jobs):
    needs()
    for x in AFTER[stage]:
        p = BASE / x / "plan.json"
        if not p.exists() or batch.missing(BASE / x, load_json(p)["tasks"]):
            raise SystemExit(f"{x} 还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit(f"几批要在同一个提交上跑：现在的提交和 {x} 的不同")
    bad, n = sealed()
    print(f"旧记录 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    if bad:
        raise SystemExit("旧记录变了")
    if stage != "off":
        if not off_same():
            raise SystemExit("关着开关的和旧记录不同：不能往下跑")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录，或者和参考不同")
    if stage == "two" and not one_passed():
        raise SystemExit("甲没有过，不跑乙")
    ok = all([batch.launch(__file__, BASE / name, name, {"design_sha256": cd.DESIGN_SHA256, "tasks": cd.tasks(name)}, n_jobs, ("--out", str(BASE))) for name in STAGES[stage]])
    return ok and (stage != "off" or off_same())


def one_passed():
    """甲重新核一遍、重新算一遍，不看存着的结论 → 核对全过，而且两条都过。"""
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        rep = verify("one", save=False)
    print(f"甲重新核过：{'核对全过，' + ('两条都过' if rep['甲']['passed'] else '有一条没过') if rep else '核对没有全过'}", flush=True)
    return bool(rep and rep["甲"]["passed"])


def off_same():
    """关着开关的和旧记录整局逐位比 → 全相同没有。每次都重新比，不存结论；只印是哪几项不同。"""
    L, bad = ct.lines_of(ct.registered(), "off/F", "off/K"), []
    for x in L:
        d = ct.whole(hs.load(BASE / x["path"]), hs.load(x["old"]), x["block"])
        bad += [f"{x['path']}：{[y for _, y in d][:5]}"] if d else []
    print(f"关着开关：{len(L)} 局，和旧记录不同的 {len(bad)} 局 {bad[:3] or ''}", flush=True)
    return not bad and len(L) > 0


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import align as al
    from cerebel.evaluation import coast as co
    from cerebel.evaluation.pause import PauseLog
    from cerebel.evaluation.stopgo import demo_starts
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out, first = BASE / name, name in ("off/F", "one")
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    cls = {"off/F": co.CoastPauseOff, "one": co.CoastPause, "off/K": co.CoastBlurOff, "two": co.CoastBlur}[name]
    scene, at, demos, goals = None, None, None, [s["goal"] for s in specs]
    for t in todo:
        t0, k = time.time(), t["instr"]
        if specs[k]["task_id"] != t["scene"]:
            raise SystemExit("指令与编号、场景对不上")
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at, demos = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"], None
        demo = first and k == 4                                     # 甲的起点照 F：#4 是示教切开那一刻的状态，连设施位姿一起
        if demo and demos is None:
            demos = demo_starts(scene, kit.cfg)
        starts = demos if demo else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
        if len(starts) != ad.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(starts)} 个起点，应为 {ad.STARTS}")
        init, desc, fixtures = starts[t["start"]]
        if first:
            sc, log = scene, PauseLog(scene)
            r, full = co.run_one(sc, kit, t, specs[k]["text"], goals, init, fixtures, log, cls), {}
        else:
            sc = al.place(scene, t, specs[k]["goal"])
            log = PauseLog(sc)
            r, full = co.run_two(sc, kit, t, specs[k]["text"], goals, init, None, log, cls)
        meta = dict(info, batch=name, **t, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=desc, fixtures="random" if fixtures is None else "demo", pid=os.getpid(), seconds=round(time.time() - t0, 2), **{a: b for a, b in r.items() if a not in t}, **({} if first else {"placed": sc.told}))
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


def feeds_of(say, saw, x):
    """乙的一局，每次采样喂的五样，和从看到的那一份、照设计另推的账拼出来的逐位比 → (不同的, 比了几次)。照 J 的 feeds_check，只是账用自己推的。"""
    import torch

    from cerebel.evaluation import align_replay as ar
    from cerebel.evaluation.redirect import digest
    torch.set_num_threads(1)
    m, bad = saw["meta"], []
    vec, names = torch.from_numpy(say[0][m["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}
    for i, y in enumerate(m["feeds"]):
        s = y["step"] - 1
        want = ar.fed(ar.due(saw, s, x["books"]), vec, names, Config())
        d = [k for k in ar.FED if y[k] != digest(want[k])] + [k for k, v in (("fed_hand", want["proprio"]), ("fed_things", want["objects"][..., :3]), ("fed_sites", want["sites"][..., :3])) if len(saw[k]) <= i or saw[k].dtype != v.dtype or saw[k][i].tobytes() != v.tobytes()]
        bad += [f"第几次采样：{sorted(set(d))}"] if d else []
    return bad, len(m["feeds"])


def sourced(rec, old, x, plan):
    """来源：这个文件该是哪一局，照旧记录自己的 meta；提交、模型。"""
    m, o = rec["meta"], old["meta"]
    want = {k: o[k] for k in ("arm", "instr", "episode", "seed", "start", "scene", "t", "file", "fixtures", "start_desc", *(("layout", "way", "blur", "mm") if x["block"] == "乙" else ()))}
    want |= {"batch": x["batch"], "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return [f"{k} 不对" for k, v in want.items() if m.get(k) != v] + (["只有说明，没有轨迹"] if m.get("nowhere") else [])


def check_group(plans, say, th, lines):
    """同一个编号的几局：读记录、核来源，照 coast_stats.check 核到底，再数成一行。"""
    n, owed, bad, steps, O, new, mine = Counter(), Counter(), [], Counter(), {}, {}, {}
    block, k, e = lines[0]["block"], lines[0]["instr"], lines[0]["episode"]
    for x in lines:
        for role in ("old", "free", "now") if x["on"] else ("old",):
            p = x[role]
            if p is None:
                continue
            if p not in O:
                O[p] = hs.load(p)
                n["旧"] += 1
            bad += [("旧记录配没配对", p, y) for y in ct.matched(O[p], role, x)]
    for x in lines:
        p, old = BASE / x["path"], O[x["old"]]
        still = block == "甲" and ct.calm(old["state_eef_pos"], old["state_eef_quat"], old["meta"]["t"])
        stay = x["on"] and (still if block == "甲" else len(old["meta"]["moves"]) < 2)
        owed.update({"stay": stay, "停以前": block == "甲" or len(old["meta"]["moves"]) > 1})
        if not p.exists():
            bad.append(("齐全", x["path"], "没有"))
            continue
        rec = hs.load(p)
        bad += [("齐全", x["path"], y) for y in sourced(rec, old, x, plans[x["batch"]])]
        steps[x["batch"]] += len(rec["action_cmd"])
        owed.update({"账": len(rec["meta"]["moves"]), "采样": len(rec["meta"]["feeds"])} if block == "乙" else {})
        owed.update({"停的步": int((rec["held"] > 0).sum())})
        got = ct.check(rec, old, x, th)
        n.update(got["n"])
        bad += [(rule, x["path"], y) for rule, y in got["bad"]]
        if got["saw"] is not None:
            d, many = feeds_of(say, got["saw"], got["x"])
            n["采样"] += many
            bad += [("喂的五样", x["path"], y) for y in d]
        if x["on"] and got["x"] is not None:
            new[x["mm"]], mine[x["mm"]] = rec, x
    row, on = {}, [x for x in lines if x["on"]]
    if on:
        row = None
        if len(new) == len(on):
            x = on[0]
            row = ct.row_one(k, e, new[None], O[x["old"]], O[x["free"]]) if block == "甲" else ct.row_two(k, e, new, {mm: O[y["old"]] for mm, y in mine.items()}, O[x["now"]], th)
    return {"n": n, "owed": owed, "bad": bad, "steps": steps, "row": row, "block": block}


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def recount(what, extra=()):
    """另写的脚本从原始记录重算 → ({数, 甲, 甲行, 乙} 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(AGAIN), str(BASE), what, "--f", ct.OLD["F"], "--k", ct.OLD["K"], "--j", ct.OLD["J"], *extra], capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return None, "另写的脚本半小时没有跑完"
    return (None, f"另写的脚本出错：{(p.stderr.strip().splitlines() or [''])[-1][:200]}") if p.returncode else (json.loads(p.stdout), "")


def same_value(x, y):
    """浮点数差不到 1e-9 算一样；整数、步号、过没过、说法要完全一样。"""
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(same_value, x, y))
    if isinstance(x, bool) or isinstance(y, bool) or not (isinstance(x, float) or isinstance(y, float)):
        return type(x) is type(y) and x == y
    return x is not None and y is not None and not isinstance(x, str) and not isinstance(y, str) and abs(x - y) < 1e-9


def differ(A, B, one, two, got):
    """报表的每个数、逐局的每一项，和另算的比 → (不同的数, 逐局不同的, 比了几个数, 比了几局)。只说哪一项、几个，不印数值。"""
    flat = lambda x: json.loads(json.dumps(x, default=lambda v: v.item()))
    a, b = flat(ct.numbers(A, B)), got["数"]
    nums, each, many = [f"{k}：只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：不同" for k in a if k in b and not same_value(a[k], b[k])], [], 0
    arms, line = ct.steps_one(one)
    for part, x, names in (("甲", arms, ct.ONE_NAMES), ("甲行", line, ct.ROW_NAMES), ("乙", ct.steps_two(two or []), ct.TWO_NAMES)):
        x, y = flat(x), got[part]
        each += [f"{part}：只有一边有的 {len(set(x) ^ set(y))} 局"] if set(x) != set(y) else []
        for i, name in enumerate(names):
            wrong = sum(not same_value(x[q][i], y[q][i]) for q in x if q in y)
            each += [f"{part}，{name}：{wrong} 局不同"] if wrong else []
        many += len(set(x) & set(y)) if part != "甲行" else 0
    return nums, each, len(a), many


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:40], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


ITEMS = (                                                           # 设计第 6 节：核什么，由哪几条问题管，数了哪几样
    ("2. 停以前逐位相同：甲比到停点，乙比到第二次喊停", ("停以前逐位相同",), ("停以前",)),
    ("3、4. 整局逐位相同：手几乎不动的、没有第二次停的、关着开关的", ("整局逐位相同",), ("整局",)),
    ("5. 滑几步、在哪一步锁、停在哪几步，从记录里的手和朝向另推；s、q、r、滑几步、够不够慢都对", ("滑几步、锁在哪", "记的账"), ("滑",)),
    ("5. 停着的每一步发的命令：滑的步逐个数对，锁住以后照旧的办法另算，爪子恰好是 0；控制器的朝向目标也对", ("发的命令", "控制器的朝向目标"), ("滑的步", "锁的步")),
    ("5. 乙：想挪多少、实际挪了多少另算；七样的偏、量的时刻都对", ("想挪多少", "看偏"), ("账", "看偏")),
    ("5. 乙：每一次真正喂给模型的五样，和另拼的逐位相同；真的历史没有变", ("喂的五样", "真的历史"), ("采样",)),
    ("6. 随机流：第几次采样用的，和旧记录同一次的相同，任务步号也相同", ("随机流",), ("随机流",)),
    ("别的：坏数只在停步的占位上；每个记录自己前后对得上", ("长度", "非有限数", "采样", "自己前后"), ("坏数", "自己")),
    ("1. 旧记录是该配的那一局", ("旧记录配没配对",), ("旧",)))
EACH, NUMBERS = "7. 另写的脚本逐局比：步号、走了多远、放在哪、掉没掉、能不能配", "7. 另写的脚本从原始记录重算报表里的每一个数"
SAVE = {"one": "one_report", "all": "main"}


def verify(what="all", n_jobs=14, say=None, golden=golden_same, extra=(), save=True):
    """what：one 只核关着的和甲，all 连乙。每一条都核完再一起看，有一条不过就停、不写报表。→ 报表，或者 False。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、off、one{'、two' if what == 'all' else ''}）；对照是 {ct.OLD['F']}、{ct.OLD['K']}、{ct.OLD['J']}"
    print(where, flush=True)
    before, many_sealed = sealed()
    names = [x for x in cd.BATCHES if what == "all" or x != "two"]
    L, bad, plans = ct.lines_of(ct.registered(), *names), [], {}
    if hashlib.sha256((lambda b: b[b.index("# 顺着停（简称 L）".encode()):][:cd.DESIGN_BYTES])(ct.DOC.read_bytes())).hexdigest() != cd.DESIGN_SHA256:
        bad.append(("齐全", "coast.md", "设计原文变了"))
    if len({x["path"] for x in L}) != len(L):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in names:
        plan, want = load_json(BASE / name / "plan.json"), {x["file"] for x in L if x["batch"] == name}
        plans[name], got = plan, [t["file"] for t in plan["tasks"]]
        bad += [("齐全", name, f"跑批的清单和登记的差 {len(set(got) ^ want) + len(got) - len(set(got))} 局")] if sorted(got) != sorted(want) else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ want)} 个")] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "几批", "不在同一个提交上"))
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, say or words(), bt.table()), ct.by_id(L), chunksize=4)
    n, owed, steps = Counter(), Counter(), Counter()
    for r in res:
        bad += r["bad"]
        n.update(r["n"])
        owed.update(r["owed"])
        steps.update(r["steps"])
    owed.update(ct.owed(L, owed.pop("stay")))
    gold, about = golden()
    # 甲一的 735 个、几乎不动的 50 个：从原始记录重新算，和登记时写死的逐个比
    one, two = ([r["row"] for r in res if r["block"] == b and r["row"] != {}] for b in ("甲", "乙"))
    fixed, listed = ct.ids(), {k: [[r["instr"], r["episode"]] for r in one if r and r[k]] for k in ("moving", "still")}
    if all(one):
        bad += [("停点的编号", k, "和登记的不同") for k in listed if sorted(listed[k]) != sorted(fixed[k]) or len(listed[k]) != ct.EXPECT[k]]
        lack = [r for r in one if r["moving"] and not r["arms"][ct.FRESH]["go"]]
        bad += [("停点的编号", "甲一", f"顺着那支继续以后不够 8 步的 {len(lack)} 个")] if lack else []
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    A = B = None
    nums, each, many, sieve = ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0, True
    if all(one) and all(two) and not any(x[0] == "停点的编号" for x in bad):
        A, B = ct.report_one(one), ct.report_two(two) if what == "all" else None
        other, x = recount("both" if what == "all" else "one", extra)
        nums, each = [x], [x]
        if other:
            nums, each, many, n["逐局"] = differ(A, B, one, two, other)
        f = A["arms"]["筛掉的"]
        sieve = f["用上的"] + f["走不到 5 毫米"] + f["不够 8 步"] == f["n"] == len(one)
        if B:                                                       # 每一对：配上的，加上至少一边缺的，要等于全部
            sieve = sieve and all(p["n"] + sum(p["lack only"].values()) + p["lack both"] == p["asked"] for p in B["places"].values())
    after, _ = sealed()
    n["停的步"] = n["滑的步"] + n["锁的步"]
    text_of = {**ct.COUNTS, "停的步": "停着的步，滑的加锁住以后的（步）"}
    text_of = {k: v for k, v in text_of.items() if k not in ("滑的步", "锁的步")}
    short = [f"{t}：应核 {owed[x]:,}，核了 {n[x]:,}" for x, t in text_of.items() if owed[x] != n[x]]
    by = Counter(rule for rule, *_ in bad)
    items = [("8. 齐全：照登记的清单，每个文件一个不多一个不少；同一个提交，没有未提交的改动；模型、种子、起点、停点", not by["齐全"], f"{len(L):,} 局，提交 {plans[names[0]]['commit'][:7]}，问题 {by['齐全']}"),
             (f"甲一的 {ct.EXPECT['moving']} 个、几乎不动的 {ct.EXPECT['still']} 个：从原始记录重新算，和登记的逐个相同；顺着那支都够 8 步", not by["停点的编号"], f"在走的 {len(listed['moving'])}，几乎不动的 {len(listed['still'])}")]
    unit = lambda c: re.search("（(.+)）", ct.COUNTS[c]).group(1)
    items += [(t, not any(by[r] for r in rules), "，".join(f"{n[c]:,} {unit(c)}" if len(counts) == 1 else f"{ct.COUNTS[c].split('（')[0]} {n[c]:,} {unit(c)}" for c in counts) + f"；不同 {sum(by[r] for r in rules)}") for t, rules, counts in ITEMS]
    items += [(EACH, not each, f"{n['逐局']:,} 局，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{many:,} 个数，不同 {len(nums)}"), ("7. 每一条都核全了，一局不少；判据里没有用到的局也数了，加起来等于全部", not short and sieve, f"{len(text_of)} 样，少了的 {len(short)}"),
              ("8. golden 10 组不变", gold, about), ("1. 旧记录照封存清单没有变，用以前、用完以后各核一遍", not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", "停点的编号", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use, full = [cost(x, steps[x]) for x in names], [[t, f"{owed[x]:,}", f"{n[x]:,}"] for x, t in text_of.items()]
    data, now = plans[names[0]]["commit"], batch.head()
    text = ["# 顺着停（L）" + ("" if what == "all" else "：甲"), "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。数据在提交 {data[:7]} 上跑，核对和报表在 {now[:7]} 上。", "", "## 核对（设计第 6 节；第 9、10 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), *ct.lines(A, B), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    rep = {"passed": A["ok"] | (B["ok"] if B else {}), "commit": data, "report_commit": now, "where": where, "items": plain(items), "counts": full, "甲": A, "乙": B, "predictions": ct.predictions(A, B), "read": ct.reading(A, B), "rows": {"甲": one, "乙": two}}
    if save:
        out = BASE / SAVE[what]
        batch.write_new({out / "report.json": dump(rep), out / "report.md": "\n".join(text) + "\n"})
        print("\n".join(text), f"全部的表见 {out / 'report.md'}", sep="\n")
    return rep


# ======================================================================
# 假批次
# ======================================================================
SMALL = {100: 10, 400: 20, 10: 3}                                   # 故意弄错时用缩小的规模：甲每条 10 个，乙每格 20 个，关着的每条 3 个；10 个起点，重抽 400 次


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


def fake_one(path, old, how, more):
    from cerebel.evaluation import coast_synth as syn
    save(Path(path), syn.play(old, how and syn.kind(how)), **INFO, **more)


def seal(files, path):
    Path(path).write_text("".join(f"{digest_of(p)}  {p}\n" for p in sorted(files)))
    return len(files), digest_of(path)


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：旧记录、封存 → 关着的 → 甲 → 核甲 → 乙 → 核全部、重算；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    from unittest import mock

    from cerebel.evaluation import coast_synth as syn
    keep, root, said = BASE, Path(root), io.StringIO()
    starts, draws = (10, 400) if small else (ad.STARTS, ct.DRAWS)
    old = {k: str(root / k) for k in "FKJ"}
    say, ok = ([syn.VEC[t] for t in syn.TEXTS], None), None
    patch = [mock.patch.object(ad, "STARTS", starts), mock.patch.object(ct, "DRAWS", draws), mock.patch.object(ct, "SCALE", SMALL if small else {}), mock.patch.dict(ct.OLD, old), mock.patch.object(ct, "IDS", root / "ids.json"), mock.patch.dict(ct.EXPECT, {"pairs": 25 if small else 640, "starts": 8 if small else 45})]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "L"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            L = ct.registered()
            files = sorted({p for x in L for p in (x["old"], x["free"], x["now"]) if p})
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                pool.starmap(fake_one, [(p, p, None, {"git_commit": "旧的", "batch": "旧的"}) for p in files], chunksize=4)
                seals = {}
                for k in "FKJ":
                    many, sha = seal([p for p in files if p.startswith(old[k])], root / f"{k}.sha256")
                    seals[k] = (str(root / f"{k}.sha256"), many), sha
                stack.enter_context(mock.patch.multiple(cd, SEALS={k: v[0] for k, v in seals.items()}, SEAL_SHA={k: v[1] for k, v in seals.items()}))
                P = [hs.load(p) for p in files if "/C_" in p]
                D = [hs.load(p) for p in files if "/D_" in p]
                rows = {k: [] for k in ("moving", "still")}
                for c, d in zip(P, D):                              # 假的一批里，在走的、几乎不动的各是哪几个
                    m, H, Q = c["meta"], c["state_eef_pos"], c["state_eef_quat"]
                    t = m["t"]
                    fast = np.linalg.norm(H[t] - H[t - 1]) >= 0.005 and len(c["held"]) - t - 80 >= 8 and len(d["held"]) - t >= 8
                    rows["moving"] += [[m["instr"], m["episode"]]] if fast else []
                    rows["still"] += [[m["instr"], m["episode"]]] if ct.calm(H, Q, t) else []
                (root / "ids.json").write_text(json.dumps(rows))
                stack.enter_context(mock.patch.dict(ct.EXPECT, {k: len(v) for k, v in rows.items()}))
                for name in cd.BATCHES:
                    mine = [x for x in L if x["batch"] == name]
                    pool.starmap(fake_one, [(BASE / x["path"], x["old"], x, {"git_commit": batch.head(), "batch": name}) for x in mine], chunksize=4)
                    (BASE / name / "plan.json").write_text(json.dumps({"tasks": [{"file": x["file"]} for x in mine], "commit": batch.head(), "ckpt_sha256": "x", "ema": "y"}))
                    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(mine)}))
                same = off_same()
            quiet = said.getvalue()
            extra = ["--starts", str(starts), "--draws", str(draws), "--moving", str(len(rows["moving"])), "--pairs", str(ct.EXPECT["pairs"]), "--least", str(ct.EXPECT["starts"]), "--n1", str(SMALL[100] if small else 100), "--n2", str(SMALL[400] if small else 400)]
            ok = lambda what="all", **kw: verify(what, n_jobs, say, lambda: (True, "假的"), extra, **kw)
            caught = spoils(ok) if spoil else {}                    # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                half, went = ok("one"), ok()
            text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-3000:]
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 四条判据", "## 甲：补回几成", "## 甲：做成", "## 甲：停在哪个阶段", "## 甲：滑几步", "## 甲：放手差", "## 甲：推盘子单列", "## 甲：掉了东西的", "## 乙：碗放盘子", "## 乙：另三条的放手位置", "## 乙：做成", "## 乙：照 K 的口径", "## 乙：连续 10 次", "## 乙：第二次停", "## 预测", "## 照第 7 节怎么读", "## 开销")
            fine = same and half and half["乙"] is None and went and all(x in text for x in heads) and len(went["predictions"]) == 14 and "做成" not in quiet and "未判" in (BASE / "one_report/report.md").read_text()
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(fine), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in went["items"] if a in (EACH, NUMBERS)) + f"；在走的 {len(rows['moving'])} 个、几乎不动的 {len(rows['still'])} 个；只核甲、甲乙一起核都走通；跑批、关着比对的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '没有')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    from unittest import mock
    got, me, L = {}, sys.modules[__name__], ct.registered()
    full, source, ids_, same, count, nums = "8. 齐全", "1. 旧记录是该配", "甲一的", "7. 另写的脚本逐局", "7. 每一条都核全", "7. 另写的脚本从原始"
    a, b = BASE / "one/steps/C_i09_ep001.npz", BASE / "two/steps/here_align_all10_i09_ep001.npz"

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

    def arms(f, block):
        """报表这边一支一份数错了：f(原来的结果, 记录, 别的) → 新的。"""
        name = "arm_one" if block == "甲" else "arm_two"
        real = getattr(ct, name)
        return lambda: mock.patch.object(ct, name, lambda rec, *z: f(real(rec, *z), rec, z))
    # 清单、来源、旧记录
    attempt("少一个回合", [a], a.unlink, by=full)
    attempt("清单少一局，文件也少", [BASE / "two/plan.json", b], lambda: (b.unlink(), (BASE / "two/plan.json").write_text(json.dumps(dict(load_json(BASE / "two/plan.json"), tasks=[t for t in load_json(BASE / "two/plan.json")["tasks"] if t["file"] != "steps/here_align_all10_i09_ep001.npz"])))), by=full)
    attempt("没有提交干净", *record(a, lambda r: r["meta"].update(git_dirty=True)), by=full)
    attempt("不在同一个提交上", *rewrite(BASE / "two/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("arm 拿批次名换掉了", *record(a, lambda r: r["meta"].update(arm="one")), by=full)
    attempt("停点差一步", *record(a, lambda r: r["meta"].update(t=r["meta"]["t"] + 1)), by=full)
    j = Path(ct.OLD["F"]) / "steps/D_i09_ep001.npz"
    attempt("旧记录变了一个文件", *record(j, lambda r: r["meta"].update(别的=1)), by="1. 旧记录照封存")
    attempt("封存清单被换掉", [Path(cd.SEALS["K"][0])], lambda: Path(cd.SEALS["K"][0]).write_text(Path(cd.SEALS["K"][0]).read_text() + "\n"), by="1. 旧记录照封存")
    # 配对
    one_ = ct.one

    def wrong(change):
        return lambda: mock.patch.object(ct, "one", lambda *z: (lambda x: change(x) if x["on"] else x)(one_(*z)))
    nxt = lambda p: re.sub(r"ep(\d+)", lambda m: f"ep{(int(m.group(1)) + 1) % 10:03d}", p)
    free = lambda x: dict(x, free=nxt(x["free"])) if x["free"] else x
    now = lambda x: dict(x, now=nxt(x["now"])) if x["now"] else x
    pull = lambda x: dict(x, free=x["free"].replace("/D_", "/C_")) if x["free"] else x

    @contextlib.contextmanager
    def blind(how):
        with how(), mock.patch.object(ct, "matched", lambda *z: []):
            yield
    attempt("配对配错了编号：不停的那支", patch=wrong(free), by=source)
    attempt("配对配错了编号：不停的那支，核来源的也没看出来", patch=lambda: blind(wrong(free)), by=same)
    attempt("配对配错了编号：J 的现在，核来源的也没看出来", patch=lambda: blind(wrong(now)), by=same)
    attempt("拿错了对照：不停拿成了拉回", patch=wrong(pull), by=source)
    real_two = ct.row_two
    attempt("乙一两档配串了", patch=lambda: mock.patch.object(ct, "row_two", lambda k, e, runs, old, now, th: real_two(k, e, runs, {10: old[15], 15: old[10]}, now, th)), by=same)
    # 735 个的条件
    level = lambda rec, t: np.hypot(*(rec["state_eef_pos"][t] - rec["state_eef_pos"][t - 1])[:2])
    real_one = ct.row_one

    def moving(f):
        def g(k, e, new, old, free):
            r = real_one(k, e, new, old, free)
            fast = bool(f(old, old["meta"]["t"]) >= ct.FAST)
            return dict(r, fast=fast, moving=bool(fast and r["arms"][ct.PULL]["go"] and r["arms"][ct.FREE]["go"]))
        return lambda: mock.patch.object(ct, "row_one", g)
    attempt("735 个的条件用成了水平的", patch=moving(level), by=ids_)
    attempt("735 个的条件，t 差了一步", patch=moving(lambda rec, t: np.linalg.norm(rec["state_eef_pos"][t + 1] - rec["state_eef_pos"][t])), by=ids_)
    attempt("登记的编号少了一个", *rewrite(ct.IDS, lambda x: x["moving"].pop()), by=ids_)
    attempt("登记的编号换了一个", *rewrite(ct.IDS, lambda x: x["still"].__setitem__(0, [8, 77])), by=ids_)
    # 少核了
    real_check, real_feeds = ct.check, feeds_of
    attempt("少核几局", patch=lambda: mock.patch.object(ct, "check", lambda rec, old, x, th: (lambda y: dict(y, n=Counter()) if x["instr"] == 7 else y)(real_check(rec, old, x, th))), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, saw, x: ([], 0) if saw["meta"]["episode"] == 3 else real_feeds(say, saw, x)), by=count)
    attempt("一局里有一处不过，后面的也要核完", *record(b, lambda r: (r["meta"]["bias"][0].__setitem__(0, 0.5), r["meta"]["feeds"][-1].update(proprio="x"))), by="5. 乙：每一次真正喂")
    # 数法：核对记录看不出来，靠另写的脚本
    attempt("方向取成停以后的", patch=lambda: mock.patch.object(ct, "row_one", lambda k, e, new, old, free: (lambda r, P, t: dict(r, v=(P[t + 1] - P[t]).tolist()))(real_one(k, e, new, old, free), old["state_eef_pos"], old["meta"]["t"])), by=same)

    def ninth(x, rec, z):
        t, stop = z[0], z[2] if len(z) > 2 else None
        r = t if stop is None else stop["r"]
        return dict(x, go=(rec["state_eef_pos"][min(r + 9, len(rec["held"]))] - rec["state_eef_pos"][t]).tolist()) if x["go"] else x
    attempt("“第 8 步”数错一步", patch=arms(ninth, "甲"), by=same)

    def opened(x, rec, z):
        if x["put"] is None:
            return x
        i = next(i for i in range(x["r"], len(rec["action_cmd"])) if rec["action_cmd"][i, 6] < 0) + 1
        at = rec["meta"]["state_objects"].index
        return dict(x, put=(1000 * (rec["state_obj_pos"][i, at(ct.THING[9]), :2] - rec["state_obj_pos"][i, at("plate_1"), :2])).tolist()) if rec["meta"]["instr"] == 9 else x
    attempt("乙一取成张爪那一步执行以后的状态", patch=arms(opened, "乙"), by=same)
    attempt("乙一没有剔掉过的", patch=lambda: mock.patch.object(ct, "DROP", 9.0), by=same)
    attempt("重抽表用错了维", patch=lambda: mock.patch.object(ct, "times", lambda pick, k, real=ct.times: real(pick, 0)), by=nums)
    attempt("甲一先除再平均", patch=lambda: mock.patch.object(ct, "regained", lambda rows, pick, real=ct.regained: (lambda y: dict(y, ratio=y["ratio"] + 0.01))(real(rows, pick))), by=nums)
    attempt("判据判反了一条", patch=lambda: mock.patch.object(ct, "between", lambda x, line, real=ct.between: not real(x, line)), by=nums)
    attempt("乙二只算了一档", patch=lambda: mock.patch.object(ct, "gap", lambda rows, cells, pick, real=ct.gap: real(rows, {n: c for n, c in cells.items() if not n.startswith("15 毫米")}, pick)), by=nums)
    attempt("看偏的位置评了分", patch=lambda: mock.patch.object(ct, "arm_two", lambda rec, stops, real=ct.arm_two: real(bt.dressed(rec, np.array(rec["meta"]["bias"])) if "bias" in rec["meta"] else rec, stops)), by=same)
    # 一局的一项差一点：主程序这边、另写的那边各来一次
    real_recount = recount

    def told(part, key, i, how):
        def f(*z):
            x, y = real_recount(*z)
            x[part][key][i] = how(x[part][key][i])
            return x, y
        return lambda: mock.patch.object(me, "recount", f)
    plus = lambda v: 1 if v is None else v + 1
    mine = lambda rec: (rec["meta"]["instr"], rec["meta"]["episode"], rec["meta"].get("mm", 10)) == (9, 1, 10)
    for name, key, i in (("喊停", "s", 6), ("锁住", "q", 7), ("继续", "r", 8)):
        attempt(f"主程序里一局的“{name}”加 1", patch=arms(lambda x, rec, z, key=key: dict(x, **{key: plus(x.get(key))}) if mine(rec) and "s" in x else x, "乙"), by=same)
        attempt(f"重算里一局的“{name}”加 1", patch=told("乙", f"{ct.FRESH} 10 #9 1", i, plus), by=same)
    attempt("主程序里一局滑了几步加 1", patch=arms(lambda x, rec, z: dict(x, n=x["n"] + 1) if mine(rec) and "n" in x else x, "甲"), by=same)
    attempt("重算里一局滑了几步加 1", patch=told("甲", f"{ct.FRESH} #9 1", 5, plus), by=same)
    attempt("重算里一局走了多远差 1e-6 毫米", patch=told("甲", f"{ct.FRESH} #9 1", 7, lambda v: v + 1e-6), by=same)
    attempt("重算里少给一局", patch=lambda: mock.patch.object(me, "recount", lambda *z: (lambda x: (x[0]["乙"].popitem(), x)[1])(real_recount(*z))), by=same)
    attempt("重算里报表的一个数不同", patch=lambda: mock.patch.object(me, "recount", lambda *z: (lambda x: (x[0]["数"].update({"甲 back ratio": x[0]["数"]["甲 back ratio"] + 1e-6}), x)[1])(real_recount(*z))), by=nums)
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    if len({x["path"] for x in L}) != len(L):
        got["清单有重的"] = False, []
    return got


def synth():
    from cerebel.evaluation import coast_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# L：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=cd.OUT)
    parsers["run"].add_argument("stage", choices=tuple(STAGES))
    parsers["run"].add_argument("--jobs", type=int, default=14)
    parsers["verify"].add_argument("what", choices=tuple(SAVE))
    parsers["worker"].add_argument("batch", choices=cd.BATCHES)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (run(a.stage, a.jobs) if a.cmd == "run" else verify(a.what) if a.cmd == "verify" else synth()) else 1)


if __name__ == "__main__":
    main()
