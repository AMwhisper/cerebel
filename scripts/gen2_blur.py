"""看偏（K）的运行入口。设计、判据、登记见 docs/gen2/blur.md，写死的数在 evaluation/blur_design.py；核对那边的清单从设计原文里读（blur_stats.registered）。

    python scripts/gen2_blur.py synth          # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_blur.py run zero       # 偏 0 的 36 局，和 J 封存的记录逐位比；有一个数不同就停
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_blur；下面两批和 verify 都会核）
    python scripts/gen2_blur.py run here       # 原位，4,800 回合
    python scripts/gen2_blur.py run moved      # 挪了的，1,000 回合
    python scripts/gen2_blur.py verify         # 先核设计第 6 节，每一条都核到底，有一条不过就停、不看成败；都过了才出表 → main/

输出在 runs/gen2_blur/（--out 换目录），不覆盖已有的；对照是 J 封存的原批，只读，用以前、用完以后各照封存清单核一遍。跑批的办法见 evaluation/batch.py：几批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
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
from cerebel.evaluation import blur_design as bd
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.batch import load_json

BASE = Path(bd.OUT)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_blur")
AGAIN = Path(__file__).with_name("gen2_blur_recount.py")
AFTER = {"zero": (), "here": ("zero",), "moved": ("zero", "here")}  # 哪几批要先跑完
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
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sealed():
    """J 的原批照封存清单逐个核 → (问题, 几个文件)。多一个、少一个、变一个都算。"""
    want = {line[66:].strip(): line[:64] for line in Path(bd.SEAL).read_text().splitlines()}
    there = {str(p) for p in Path(bd.J).rglob("*") if p.is_file()}
    with Pool(8) as pool:
        got = dict(zip(want, pool.map(digest_of, want, chunksize=64))) if set(want) <= there else {}
    return [f"多出来或者少了 {len(there ^ set(want))} 个"] * (there != set(want)) + [f"变了 {sum(got[k] != v for k, v in want.items())} 个"] * (bool(got) and got != want), len(want)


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
    bad, n = sealed()
    print(f"J 的原批 {n:,} 个文件，照封存清单{'没有变' if not bad else bad}", flush=True)
    if bad:
        raise SystemExit("J 的原批变了")
    if name != "zero":
        if not zero_same():
            raise SystemExit("偏 0 的 36 局和 J 的不同：不能往下跑")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": bd.DESIGN_SHA256, "tasks": bd.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name != "zero" or zero_same())


def zero_same():
    """偏 0 的 36 局和 J 的记录逐位比 → 全相同没有。每次都重新比，不存结论；只印是哪几项不同。"""
    L, bad = [x for x in bt.registered() if x["mm"] == 0], []
    for x in L:
        d = bt.zero_same(hs.load(BASE / "zero" / x["file"]), hs.load(Path(bd.J) / x["align"]))
        bad += [f"{x['file']}：{d[:5]}"] if d else []
    print(f"偏 0：{len(L)} 局，和 J 的记录不同的 {len(bad)} 局 {bad[:3] or ''}", flush=True)
    return not bad and len(L) == 36


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import align as al
    from cerebel.evaluation import blur as bl
    from cerebel.evaluation.pause import PauseLog
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    scene, at = None, None
    for t in todo:
        t0, k = time.time(), t["instr"]
        if specs[k]["task_id"] != t["scene"]:
            raise SystemExit("指令与编号、场景对不上")
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"]
        if len(scene.init_states) != ad.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(scene.init_states)} 个起点，应为 {ad.STARTS}")
        sc = al.place(scene, t, specs[k]["goal"])
        log = PauseLog(sc)
        r, full = bl.run(sc, kit, t, specs[k]["text"], [s["goal"] for s in specs], scene.init_states[t["start"]], None, log)      # 挪不成会报 NoPlace：J 都挪成了，这里不该有
        meta = dict(info, batch=name, **t, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", fixtures="random", pid=os.getpid(), seconds=round(time.time() - t0, 2), **{a: b for a, b in r.items() if a not in t}, placed=sc.told)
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


def feeds_of(say, saw):
    """这个记录每次采样喂的，和从看到的那一份另拼的逐位比 → (不同的, 比了几次)。"""
    import torch

    from cerebel.evaluation.align_replay import feeds_check
    torch.set_num_threads(1)
    bad = feeds_check(saw, torch.from_numpy(say[0][saw["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())
    return bad, 0 if bad and bad[0].startswith("喂的次数") else len(saw["meta"]["feeds"])


def sourced(rec, x, plan):
    """来源：照登记的清单，这个文件该是哪一局；提交、模型、起点。"""
    m = rec["meta"]
    want = {"layout": x["layout"], "way": "align", "blur": x["blur"], "mm": x["mm"], "instr": x["instr"], "episode": x["episode"], "seed": x["seed"], "start": x["start"], "file": x["file"], "arm": "A", "t": None, "batch": x["batch"],
            "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "fixtures": "random", "start_desc": f"init_states[{x['start']}]"}
    return [f"{k} 不对" for k, v in want.items() if m.get(k) != v] + (["只有说明，没有轨迹"] if m.get("nowhere") else [])


def check_group(plans, commit, tables, say, lines):
    """同一个编号的几局：读记录、核来源，再照 blur_stats.group 核到底。"""
    K, J, bad, owed, steps = {}, {}, [], bt.owed(lines), Counter()
    for x in lines:
        p = BASE / x["batch"] / x["file"]
        if not p.exists():
            bad.append(("齐全", x["file"], "没有"))
            continue
        rec = K[x["file"]] = hs.load(p)
        bad += [("齐全", x["file"], y) for y in sourced(rec, x, plans[x["batch"]])]
        m = rec["meta"]
        steps[x["batch"]] += len(rec["held"])
        owed.update({"量": 2 + max(len(m["moves"]) - 1, 0), "想挪": len(m["moves"]), "挪手": len(m["moves"]), "历史": len(m["samples"]), "采样": len(m["feeds"])})
    for path in {x[w] for x in lines for w in (bt.ALIGN, bt.NOW)}:
        if (Path(bd.J) / path).exists():
            J[path] = hs.load(Path(bd.J) / path)
        else:
            bad.append(("对照", path, "没有"))
    got = bt.group(lines, K, J, commit, *tables, partial(feeds_of, say))
    return dict(got, bad=bad + got["bad"], owed=owed, steps=steps)


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def recount(extra=()):
    """另写的脚本从原始记录重算 → ({数, 逐局} 或 None, 出了什么错)。"""
    try:
        p = subprocess.run([sys.executable, str(AGAIN), str(BASE), str(bd.J), *extra], capture_output=True, text=True, timeout=1800)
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


def differ(rep, rows, got):
    """报表的每个数、逐局的每一项，和另算的比 → (不同的数, 逐局不同的, 比了几个数, 比了几局)。只说哪一项、几个，不印数值。"""
    flat = lambda x: json.loads(json.dumps(x, default=lambda v: v.item()))
    a, b, x, y = flat(bt.numbers(rep)), got["数"], flat(bt.steps_of(rows)), got["逐局"]
    nums = [f"{k}：只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：不同" for k in a if k in b and not same_value(a[k], b[k])]
    each = [f"逐局：只有一边有的 {len(set(x) ^ set(y))} 局"] if set(x) != set(y) else []
    for i, name in enumerate(bt.STEP_NAMES):
        many = sum(not same_value(x[q][i], y[q][i]) for q in x if q in y)
        each += [f"逐局，{name}：{many} 局不同"] if many else []
    return nums, each, len(a), len(set(x) & set(y))


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:40], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


ITEMS = (                                                           # 设计第 6 节：核什么，由哪几条问题管
    ("1. 偏 0 的 36 局，走新的这条路，和 J 的记录逐位相同", ("偏 0 和 J 逐位相同",), ("偏 0 逐位",)),
    ("2. 起始状态和 J 同场景同编号的逐字节相同；随机流按第几次采样对，两边都有的那一段一样", ("起始状态", "随机流", "摆场景"), ("起始", "随机流", "摆场景")),
    ("3. 七样各偏多少，和照公式重新生成的逐字节相同；量的时候真的在哪、看到的在哪都对", ("七样各偏多少", "量的时候看到的"), ("七样", "量")),
    ("4. 弄偏了没有：第一次停比 J 多出来的正好是要抓的偏的；第二次停照真位置、偏、实际挪了的另算", ("两次停想挪多少",), ("想挪",)),
    ("5. 每一次真正喂给模型的五样，和从真状态、偏、另推的账拼出来的逐位相同；真的历史没有变", ("喂的五样", "真的历史"), ("采样", "历史")),
    ("6. 停在哪几步、每次挪手的账照设计另推；坏数只在停步的占位上；每个记录自己前后对得上", ("长度", "非有限数", "停在哪几步", "挪手的账", "采样", "自己前后"), ("局", "挪手", "坏数")),
    ("8. 对照是 J 原批里该配的那一局，有真轨迹", ("对照",), ("对照",)))
STEPS, NUMBERS = "6、7. 另写的脚本逐局比：步号、想挪和实际挪了多少、做没做成、哪样没做成、碰倒、手偏的比例，都用真的位置", "7. 另写的脚本从原始记录重算报表里的每一个数"


def verify(n_jobs=14, say=None, golden=golden_same, extra=()):
    """每一条都核完再一起看，有一条不过就停、不写报表。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    where = f"核的是 {BASE}（synth、zero、here、moved）；对照是 {bd.J}，封存清单 {bd.SEAL}"
    print(where, flush=True)
    before, many_sealed = sealed()
    L, bad, plans = bt.registered(), [], {}
    if hashlib.sha256((lambda b: b[b.index("# 看偏（简称 K）".encode()):][:bd.DESIGN_BYTES])(bt.DOC.read_bytes())).hexdigest() != bd.DESIGN_SHA256:
        bad.append(("齐全", "blur.md", "设计原文变了"))
    if len({x["file"] for x in L}) != len(L):
        bad.append(("齐全", "登记的清单", "有两局撞成同一个文件"))
    for name in bd.BATCHES:
        mine = [x for x in L if x["batch"] == name]
        plan = plans[name] = load_json(BASE / name / "plan.json")
        keys = ("file", "layout", "blur", "mm", "instr", "episode", "start", "seed")
        want, got = Counter(tuple(x[k] for k in keys) for x in mine), Counter(tuple(t.get(k) for k in keys) for t in plan["tasks"])
        bad += [("齐全", name, f"跑批的清单和登记的差 {sum(((want - got) + (got - want)).values())} 局")] if want != got else []
        there = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}
        bad += [("齐全", name, f"文件多出来或者少了 {len(there ^ {x['file'] for x in mine})} 个")] if there != {x["file"] for x in mine} else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append(("齐全", "几批", "不在同一个提交上"))
    commit = load_json(Path(bd.J) / "here/plan.json")["commit"]
    angles = 2 * np.pi * np.random.default_rng(ad.ANGLE_SEED).random((11, 400, 2, 10))      # J 挪动方向的表，重新生成
    say, groups = say or words(), list(bt.by_id(L).values())
    with Pool(n_jobs) as pool:
        res = pool.map(partial(check_group, plans, commit, (bt.table(), angles), say), groups, chunksize=4)
    n, owed, steps = Counter(), Counter(), Counter()
    for r in res:
        bad += r["bad"]
        n.update(r["n"])
        owed.update(r["owed"])
        steps.update(r["steps"])
    gold, about = golden()
    # 另写的脚本：记录齐了就算，别的条过没过都比；结果只说对不对得上
    rows, rep, nums, each, many = [r["row"] for r in res if r["row"] != {}], None, ["有的编号不齐，没有算"], ["有的编号不齐，没有比"], 0
    if all(rows):
        other, x = recount(extra)
        rep, nums, each = bt.report(rows, L), [x], [x]
        if other:
            nums, each, many, n["逐局"] = differ(rep, rows, other)
    after, _ = sealed()
    short = [f"{text}：应核 {owed[x]:,}，核了 {n[x]:,}" for x, text in bt.OWED.items() if owed[x] != n[x]]
    by = Counter(rule for rule, *_ in bad)
    items = [("8. 齐全：照登记的清单，每一格、每个文件名一个不多一个不少；同一个提交，没有未提交的改动；模型、种子、起点", not by["齐全"], f"{len(L):,} 局，提交 {plans['here']['commit'][:7]}，问题 {by['齐全']}")]
    items += [(text, not any(by[r] for r in rules), "，".join(f"{bt.OWED[c].split('（')[0] if i else ''}{'：' if i else ''}{n[c]:,} {re.search('（(.+)）', bt.OWED[c]).group(1)}" for i, c in enumerate(counts)) + f"；不同 {sum(by[r] for r in rules)}") for text, rules, counts in ITEMS]
    items += [(STEPS, not each, f"{n['逐局']:,} 局，不同的 {len(each)} 项"), (NUMBERS, not nums, f"{many:,} 个数，不同 {len(nums)}"),
              ("7. 每一条都核全了，一局不少", not short, f"{len(bt.OWED)} 样，少了的 {len(short)}"),
              ("8. golden 10 组不变", gold, about), ("8. J 的原批照封存清单没有变，用以前、用完以后各核一遍", not before and not after, f"{many_sealed:,} 个文件，问题 {len(before) + len(after)}")]
    if set(by) - {"齐全", *(r for _, rules, _ in ITEMS for r in rules)}:
        raise SystemExit(f"有的问题没有归到哪一条：{set(by)}")
    if not all(ok for _, ok, _ in items):
        return refuse(items, [*before, *after, *short, *each, *nums, *(f"［{r}］{c} {p}" for r, c, p in bad)])
    use = [cost(x, steps[x]) for x in bd.BATCHES]
    full = [[text, f"{owed[x]:,}", f"{n[x]:,}"] for x, text in bt.OWED.items()]
    data, now = plans["here"]["commit"], batch.head()
    text = ["# 看偏（K）", "", f"{where}；golden {GOLDEN[1]} 对 {GOLDEN[0]}。数据在提交 {data[:7]} 上跑，核对和报表在 {now[:7]} 上。", "", "## 核对（设计第 6 节；第 9 条是合成检查，见 synth/）", "", *item_table(items), "各核了多少：", "", *hs.table(["", "应核", "核了"], full), *bt.lines(rep), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    batch.write_new({BASE / "main/report.json": dump({"passed": {str(k): v for k, v in rep["tests"]["ok"].items()}, "commit": data, "report_commit": now, "where": where, "items": plain(items), "counts": full, **rep, "rows": rows}), BASE / "main/report.md": "\n".join(text) + "\n"})
    print("\n".join(text), f"全部的表见 {BASE / 'main/report.md'}", sep="\n")
    return True


# ======================================================================
# 假批次
# ======================================================================
SMALL = {400: 20, 200: 10, 100: 10, 50: 5}                          # 故意弄错时用缩小的规模：每格几个编号，5 个起点，重抽 400 次


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


INFO = {"git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "fixtures": "random", "scene_name": "假的"}


def fake_one(root, name, commit, t):
    from cerebel.evaluation import blur_synth as syn
    save(Path(root) / name / t["file"], syn.play(t) if "mm" in t else syn.play_j(t), **INFO, git_commit=commit, batch=name, start_desc=f"init_states[{t['start']}]")


def fake_batch(pool, root, name, T, commit):
    pool.starmap(fake_one, [(str(root), name, commit, t) for t in T], chunksize=4)
    (Path(root) / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": commit, "ckpt_sha256": "x", "ema": "y"}))
    (Path(root) / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(T)}))


def seal(root, path):
    Path(path).write_text("".join(f"{digest_of(p)}  {p}\n" for p in sorted(Path(root).rglob("*")) if p.is_file()))


def fake(root, small=False, n_jobs=14, spoil=True):
    """假批次从头走完：J 的假对照、封存 → 偏 0 → 原位 → 挪了的 → 核对、报表、重算；再故意弄错一处，核对都要停下、不写报表。→ [(名称, 过不过, 说明)]"""
    global BASE
    import contextlib
    import io
    from unittest import mock

    from cerebel.evaluation import blur_synth as syn
    keep, root, said = BASE, Path(root), io.StringIO()
    scale, starts, draws = (SMALL, 5, 400) if small else ({}, ad.STARTS, bt.DRAWS)
    extra = ["--starts", str(starts), "--draws", str(draws), "--scale", ",".join(f"{a}:{b}" for a, b in scale.items())]
    say = [syn.VEC[t] for t in syn.TEXTS], None
    ok = lambda **kw: verify(n_jobs, say, lambda: (True, "假的"), extra, **kw)
    patch = [mock.patch.object(ad, "STARTS", starts), mock.patch.object(bt, "SCALE", scale), mock.patch.object(bt, "DRAWS", draws), mock.patch.object(bd, "CELLS", tuple((a, b, mm, scale.get(n, n)) for a, b, mm, n in bd.CELLS)), mock.patch.object(bd, "J", str(root / "J")), mock.patch.object(bd, "SEAL", str(root / "J.sha256"))]
    with contextlib.ExitStack() as stack:
        for p in patch:
            stack.enter_context(p)
        try:
            BASE = root / "K"
            (BASE / "synth").mkdir(parents=True)
            (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
            L = bt.registered()
            pairs = {x[w]: ad.task(x["layout"], w, x["instr"], x["episode"]) for x in L for w in (bt.ALIGN, bt.NOW)}
            with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
                for name in ("here", "moved"):
                    fake_batch(pool, root / "J", name, [t for path, t in sorted(pairs.items()) if path.startswith(name)], "J 的提交")
                seal(root / "J", root / "J.sha256")
                for name in bd.BATCHES:
                    fake_batch(pool, BASE, name, bd.tasks(name), batch.head())
                same = zero_same()
            quiet = said.getvalue()
            caught = spoils(ok) if spoil else {}                    # {弄错了什么: (停下了没有, 哪几条没过)}
            with contextlib.redirect_stdout(said):
                went = ok()
            text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-3000:]
            rep = load_json(BASE / "main/report.json") if went else None
            n = sum(1 for _ in root.rglob("*.npz"))
            heads = ("## 每一档七项各过没过", "## 七项的数", "## 主表", "## 三件事分开报", "## 每条指令每一格做成多少", "## 每条指令的差", "## 没做成的分四样", "## 每次挪手", "## 碰到别的东西", "## 只偏一端", "## 挪了的三档，共同的前 50", "## 预测", "## 照第 7 节怎么读", "## 开销")
            out = [(f"假批次从头走完报表（{n:,} 个假记录）", bool(same and went and all(x in text for x in heads) and len(rep["predictions"]) == 13 and "做成" not in quiet), "；".join(f"{a.split('：')[0]}：{c}" for a, _, c in rep["items"] if a in (STEPS, NUMBERS)) + "；跑批、偏 0 比对的时候不露成败" if went else text)]
            if spoil:
                out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(v for v, _ in caught.values()), f"{len(caught) - 1} 种，另有一份没有弄错的照样走完；没停下、或者该抓的那一条没抓住的 {[k for k, (v, _) in caught.items() if not v] or 0}。各由哪几条抓住：" + "；".join(f"{k} → {' + '.join(b) or ('走完' if k == CLEAN else '拒绝往下走')}" for k, (_, b) in caught.items())))
        finally:
            BASE = keep
    return out


CLEAN = "对照：没有弄错的，照样走完"


def spoils(ok):
    """→ {弄错了什么: (停下了、而且该抓的那一条抓住了没有, 哪几条没过)}。每种改完试一遍，再改回来。"""
    import contextlib
    import io
    from unittest import mock
    got, me = {}, sys.modules[__name__]
    L = bt.registered()
    file = lambda c, k=9, e=3: next(BASE / x["batch"] / x["file"] for x in L if (x["cell"], x["instr"], x["episode"]) == (c, k, e))
    full, source, same, count = "8. 齐全", "8. 对照", "6、7. 另写", "7. 每一条都核全"

    def attempt(what, paths=(), change=lambda: None, patch=contextlib.nullcontext, by=""):
        """by：该抓住它的那一条，表里那一行的开头。paths：改以前先记住，试完放回去。"""
        was, said = {p: p.read_bytes() for p in paths}, io.StringIO()
        change()
        try:
            with contextlib.redirect_stdout(said), patch():
                went = ok()
        except SystemExit as x:
            went, said = False, io.StringIO(f"| 拒绝：{str(x)[:20]} | **不通过** |")
        rows = [x.split(" | ")[0][2:] for x in said.getvalue().splitlines() if x.startswith("| ") and "| **不通过** |" in x]
        got[what] = not went and not (BASE / "main").exists() and any(x.startswith(by) for x in rows), [re.split("[：，；]", x)[0] for x in rows]
        shutil.rmtree(BASE / "main", ignore_errors=True)            # 没停下的会写出报表：在临时目录里，删掉再试下一种
        for p, b in was.items():
            p.parent.mkdir(parents=True, exist_ok=True)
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
    # 清单、来源
    plan = BASE / "here/plan.json"
    gone = [BASE / "here" / x["file"] for x in L if x["cell"] == "here_goal20"]

    def drop_cell():
        for p in gone:
            p.unlink()
        x = load_json(plan)
        plan.write_text(json.dumps(dict(x, tasks=[t for t in x["tasks"] if (t["blur"], t["mm"]) != ("goal", 20)])))
    attempt("漏了一整格，清单和文件一起漏", [plan, *gone], drop_cell, by=full)

    def crash():
        x, old = load_json(plan), [BASE / "here" / y["file"] for y in L if y["cell"] in ("here_all10", "here_all15", "here_all20")]
        for p in old:                                               # 文件名不带几毫米：后跑的被当成跑过的跳过去
            to = p.with_name(re.sub(r"_all\d+_", "_all_", p.name))
            if not to.exists():
                p.rename(to)
            else:
                p.unlink()
        plan.write_text(json.dumps(dict(x, tasks=[dict(t, file=re.sub(r"_all\d+_", "_all_", t["file"])) for t in x["tasks"]])))
    attempt("两档撞成同一个文件", [plan, *(BASE / "here" / x["file"] for x in L if x["cell"] in ("here_all10", "here_all15", "here_all20"))], crash, by=full)
    for p in (BASE / "here/steps").glob("*_all_i*"):
        p.unlink()
    attempt("某一格的档位，跑的和记的一起弄错", *record(file("here_all10"), lambda r: r["meta"].update(mm=15)), by=full)
    attempt("某一格哪一端看偏，记错了", *record(file("here_thing20"), lambda r: r["meta"].update(blur="goal")), by=full)
    attempt("少一个回合", [file("here_all20")], file("here_all20").unlink, by=full)
    attempt("没有提交干净", *record(file("here_all15"), lambda r: r["meta"].update(git_dirty=True)), by=full)
    attempt("不在同一个提交上", *rewrite(BASE / "moved/plan.json", lambda x: x.update(commit="别的")), by=full)
    attempt("清单里种子错了一个", *rewrite(plan, lambda x: x["tasks"][7].update(seed=5)), by=full)
    attempt("只有挪不成的说明，当成了轨迹", *record(file("goal_all10"), lambda r: r["meta"].update(nowhere=True)), by=full)
    # 封存的原批
    j = Path(bd.J) / next(x["now"] for x in L if (x["cell"], x["instr"], x["episode"]) == ("here_all10", 9, 3))
    attempt("J 的原批变了一个文件", *record(j, lambda r: r["meta"].update(别的=1)), by="8. J 的原批")
    extra_ = Path(bd.J) / "here/多出来的"
    attempt("J 的原批多了一个文件", (), lambda: extra_.write_text("x"), by="8. J 的原批")
    extra_.unlink()
    # 配对
    one_ = bt.one

    def wrong(change):
        def f(*a):
            x = one_(*a)
            return change(x, one_) if x["mm"] else x
        return lambda: mock.patch.object(bt, "one", f)
    next_ = lambda x, real: dict(x, now=real(x["layout"], x["blur"], x["mm"], x["instr"], (x["episode"] + 1) % 5)["now"])
    other = lambda x, real: dict(x, now=real("here", x["blur"], x["mm"], x["instr"], x["episode"])["now"])
    blind = lambda how: lambda: stack(how(), mock.patch.object(bt, "matched", lambda *a: []))

    @contextlib.contextmanager
    def stack(*c):
        with contextlib.ExitStack() as s:
            for x in c:
                s.enter_context(x)
            yield
    attempt("配对配错了编号", patch=wrong(next_), by=source)
    attempt("配对配错了编号，核来源的也没看出来", patch=blind(wrong(next_)), by=same)
    attempt("拿错了场景的对照", patch=wrong(other), by=source)
    attempt("拿错了场景的对照，核来源的也没看出来", patch=blind(wrong(other)), by=same)
    # 少核了
    real_check, real_feeds = bt.check, feeds_of

    def lazy(rec, partner, x, *a):
        y = real_check(rec, partner, x, *a)
        return dict(y, n=Counter()) if x["cell"] == "goal_all15" else y
    attempt("某一档少核了几局", patch=lambda: mock.patch.object(bt, "check", lazy), by=count)
    attempt("有一局的喂入没有核", patch=lambda: mock.patch.object(me, "feeds_of", lambda say, saw: ([], 0) if saw["meta"]["mm"] == 15 and saw["meta"]["episode"] == 3 else real_feeds(say, saw)), by=count)
    attempt("一组里有一处不过，后面的也要核完", *record(file("here_all10"), lambda r: (r["meta"]["bias"][0].__setitem__(0, 0.5), r["meta"]["feeds"][2].update(proprio="x"))), by="5. ")
    # 数法：核对记录看不出来，靠另写的脚本
    facts = bt.facts
    attempt("拿看偏的位置评了分", patch=lambda: mock.patch.object(bt, "facts", lambda rec: facts(bt.dressed(rec, np.array(rec["meta"]["bias"]))) if "bias" in rec["meta"] else facts(rec)), by=same)
    attempt("掉没掉的线弄错", patch=lambda: mock.patch.object(ad, "GONE", 1.0), by=same)
    attempt("手偏投到了目的地的方向上", patch=lambda: mock.patch.dict(bt.ENDS, {k: (b, a) for k, (a, b) in bt.ENDS.items()}), by=same)
    attempt("主程序里一项过没过判反了", patch=lambda: mock.patch.object(bt, "judge", flipped(bt.judge)), by="7. 另写")
    attempt("挪了的那几项忘了算进七项", patch=lambda: mock.patch.object(bt, "judge", lambda *a, real=bt.judge: {mm: v[:5] for mm, v in real(*a).items()}), by="7. 另写")
    attempt("最高实测档报错了", patch=lambda: mock.patch.object(bt, "highest", lambda J, real=bt.highest: 10 if real(J) == 20 else 20), by="7. 另写")
    # 一局的一项差一点：主程序这边、另写的那边各来一次
    pick = lambda rec: rec["meta"].get("mm") == 15 and (rec["meta"]["instr"], rec["meta"]["episode"]) == (9, 3)
    more = {"拿起来": ("lift", 0), "第一次合爪": ("close", 1), "第一次张爪": ("leave", 2), "第二次挪": ("second", 3)}
    real_recount = recount

    def told(i, how):
        def f(extra=()):
            x, y = real_recount(extra)
            x["逐局"]["here_all15 #9 3"][i] = how(x["逐局"]["here_all15 #9 3"][i])
            return x, y
        return lambda: mock.patch.object(me, "recount", f)
    plus = lambda v: 1 if v is None else v + 1
    for name, (key, i) in more.items():
        attempt(f"主程序里一局的“{name}”加 1", patch=lambda key=key: mock.patch.object(bt, "facts", lambda rec: dict(facts(rec), **({key: plus(facts(rec)[key])} if pick(rec) else {}))), by=same)
        attempt(f"重算里一局的“{name}”加 1", patch=told(i, plus), by=same)
    attempt("主程序里一局的想挪多少差 1e-6 毫米", patch=lambda: mock.patch.object(bt, "facts", lambda rec: (lambda x: dict(x, wants=[[x["wants"][0][0] + 1e-6, x["wants"][0][1]], *x["wants"][1:]]) if pick(rec) else x)(facts(rec))), by=same)
    attempt("重算里一局的想挪多少差 1e-6 毫米", patch=told(12, lambda v: [v[0] + 1e-6, *v[1:]]), by=same)
    attempt("重算里少给一局", patch=lambda: mock.patch.object(me, "recount", lambda extra=(): (lambda x: (x[0]["逐局"].popitem(), x)[1])(real_recount(extra))), by=same)
    attempt("重算里报表的一个数不同", patch=lambda: mock.patch.object(me, "recount", lambda extra=(): (lambda x: (x[0]["数"].update({"here_all10 − 现在 diff": x[0]["数"]["here_all10 − 现在 diff"] + 1e-6}), x)[1])(real_recount(extra))), by="7. 另写")
    attempt("对照")
    _, by = got.pop("对照")
    got[CLEAN] = not by, by
    return got


def flipped(real):
    """每一档的第一项，过没过判反。"""
    def f(*a):
        return {mm: [dict(v[0], ok=not v[0]["ok"]), *v[1:]] for mm, v in real(*a).items()}
    return f


def synth():
    from cerebel.evaluation import blur_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", small=True)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# K：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=bd.OUT)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    for c in ("run", "worker"):
        parsers[c].add_argument("batch", choices=bd.BATCHES)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (run(a.batch, a.jobs) if a.cmd == "run" else {"synth": synth, "verify": verify}[a.cmd]()) else 1)


if __name__ == "__main__":
    main()
