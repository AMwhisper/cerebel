"""小闭环"放碗后换指令"的运行入口（设计、种子、门槛见 docs/gen2/handoff.md；写死的数在 evaluation/handoff_design.py）。

    python scripts/gen2_handoff.py run check            # 核对批：两条链 × 三支 × 20，报出那一步就结束；另有 30 个关掉记录器的短回合
    python scripts/gen2_handoff.py verify check         # 四条核对 → check.json、check.md；有一条不符退出码 1
    python scripts/gen2_handoff.py run baseline         # 基线批：只跑十步，两条链 × 20；另有 10 个整条重跑。核对批没有通过就拒绝
    python scripts/gen2_handoff.py verify baseline      # 齐全、重跑逐位相同、起点、门槛、各张表、开销估算 → baseline.json、baseline.md（已有时加 --out 新目录）
    python scripts/gen2_handoff.py run formal | noise   # 正式批、噪声诊断：没有批准，默认拒绝；批准之后加 --jingqi_approved
    python scripts/gen2_handoff.py verify formal        # 两批都齐全之后才跑：先做五条核对，都过了才读结果 → formal.json、formal.md

输出在 runs/gen2_handoff/<批>/：plan.json（提交号、清单）、<组>/<链>_<支>_ep<回合>.npz（每回合一个，写完才改名，改名即完成）、worker<i>.log。
中断后用同一条命令续跑：同一个提交、同样的种子，只补没有的回合，不覆盖已有的。必须从没有未提交改动的提交上跑。
核对和报表只读 npz，不载入 LIBERO。
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH, ROOT
from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_extra as hx
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import confirm_score as cs
from cerebel.evaluation.seal import is_dev, load_record

BASE = Path("runs/gen2_handoff")
V21 = "runs/gen2_v2_1/a1/P1_i{k}_dev0/steps/{k:02d}_ep{ep:03d}.npz"       # V2.1 的 P1，开发半边的前 50 个回合
V21_ALL = "runs/gen2_v2_1/a1/P1_i{k}_{half}{part}/steps/{k:02d}_ep{ep:03d}.npz"      # V2.1 的 P1，全部 200 个回合（只用来核起点）
EXTRA_HEAD = ["## 补的报表（基线后加，只作诊断，不改主判断）", ""]
EXPECT = {"S": 17, "D": 18}                                         # 核对批每支应报出几个（设计第 6 节）


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def load_json(p):
    return json.loads(Path(p).read_text())


# ======================================================================
# 运行
# ======================================================================
def allowed(batch, approved):
    b = hd.BATCHES[batch]
    if not b["approved"] and not approved:
        raise SystemExit(f"{b['name']}没有批准，拒绝运行。Jingqi 批准之后才能加 --jingqi_approved")
    before = {"baseline": ("check", "passed"), "formal": ("baseline", "gate_passed"), "noise": ("baseline", "gate_passed")}.get(batch)
    if before:
        p = BASE / before[0] / f"{before[0]}.json"
        if not p.exists() or not load_json(p)[before[1]]:
            raise SystemExit(f"{hd.BATCHES[before[0]]['name']}还没有通过，不能跑{b['name']}")


def run(batch, n_jobs, approved):
    allowed(batch, approved)
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("有未提交的改动：先提交再跑，记录里的运行版本才说得清")
    head, out, jobs = git("rev-parse", "HEAD"), BASE / batch, hd.tasks(batch)
    plan = {"batch": batch, "commit": head, "design_sha256": hd.DESIGN_SHA256, "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "tasks": jobs}
    p = out / "plan.json"
    if p.exists():
        if load_json(p) != plan:
            raise SystemExit(f"{p} 与这次的提交或清单不同：不能接着跑，也不覆盖")
    else:
        out.mkdir(parents=True)
        p.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    todo = sum(not (out / t["file"]).exists() for t in jobs)
    print(f"{hd.BATCHES[batch]['name']}：{len(jobs)} 个回合，还差 {todo} 个；提交 {head[:7]}", flush=True)
    t0, n_jobs = time.time(), min(n_jobs, max(todo, 1))
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    procs = []
    for i in range(n_jobs if todo else 0):
        with open(out / f"worker{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "worker", batch, str(i), str(n_jobs), *(["--jingqi_approved"] if approved else [])],
                                          env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in procs]
    left = sum(not (out / t["file"]).exists() for t in jobs)
    with open(out / "queue.jsonl", "a") as f:
        f.write(json.dumps({"wall": round(time.time() - t0, 1), "jobs": n_jobs, "ran": todo - left, "left": left, "codes": codes, "commit": head}) + "\n")
    print(f"总计 {time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 个")
    sys.exit(1 if left or any(codes) else 0)


def demo_starts(cfg, a, scene):
    """D 链的起点：任务 3 示教在 split_frame 时刻的状态，连设施位姿一起 → [(扁平状态, 说明, 设施位姿)]。与 eval_libero.py 的 split_frame_starts 同一办法
    （脚本之间不互相导入，所以这里另写；核对批拿 V2.1 的记录逐位核对起点）。"""
    import h5py

    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.envs.libero.specs import COMPOSITE_TASK
    segments, _, _ = load_segments(cfg)
    _, val = split_by_demo(segments, a.n_val_demos, a.split_seed)   # 与训练时相同的划分，只用来注明来源
    val_demos = {s["demo"] for s in val if s["task"] == COMPOSITE_TASK}
    out = []
    with h5py.File(cfg.states_path, "r") as ext, h5py.File(ROOT / "data/LIBERO-datasets/libero_goal" / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            if "split_frame" in g[d].attrs:                         # 抽屉从未打开的示教没有切分点
                f = int(g[d].attrs["split_frame"])
                out.append((raw["data"][d]["states"][f], f"{d}@split_frame={f} ({'val' if d in val_demos else 'train'})",
                            scene.demo_fixture_placement(raw["data"][d].attrs["model_file"])))
    return out


def worker(batch, i, n, approved):
    """一个进程：清单按（链，记录器开关）排好后每 n 个取一个，已有的跳过；场景只在换链或换开关时重建。"""
    allowed(batch, approved)
    import torch

    from cerebel.envs.libero import LiberoGoalScene, instruction_specs
    from cerebel.evaluation.handoff import ChainLog, Kit, PlainLog, run_chain
    from cerebel.policies.loading import load_policy, policy_action_spec, weights_digest
    from cerebel.provenance import collect, sha256_file
    out = BASE / batch
    mine = sorted(hd.tasks(batch), key=lambda t: (t["chain"], not t["record"]))[i::n]      # 按整张清单分，不看哪些已经有了：各进程启动时刻不同
    todo = [t for t in mine if not (out / t["file"]).exists()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sha = sha256_file(hd.CKPT)
    policy, a, cfg, ck = load_policy(hd.CKPT, dev)
    ema = weights_digest(policy.state_dict())
    if (sha, ema) != (hd.CKPT_SHA256, hd.CKPT_EMA):
        raise SystemExit(f"模型不是登记的那一个：{sha} {ema}")
    specs = instruction_specs()
    for c, idx in hd.INDEX.items():
        if tuple(specs[k]["text"] for k in idx) != hd.CHAINS[c]:
            raise SystemExit(f"{c} 链的指令与编号对不上")
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    if bool(getattr(a, "object_names", False)) != (ck.get("name_embeddings") is not None):
        raise SystemExit("checkpoint 的物体名字向量不对")
    kit = Kit(policy, cfg, vec.__getitem__, ck.get("name_embeddings"), {s["text"]: s["goal"] for s in specs}, load_json(REGIONS_PATH)["instructions"],
              policy_action_spec(a), dev)
    prov = collect()
    info = {"git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"], "ckpt": hd.CKPT, "ckpt_sha256": sha, "ema": ema, "control": "delta", "batch": batch}
    scene, key, starts = None, None, None
    for t in todo:
        if key != (t["chain"], t["record"]):
            if scene is not None:
                scene.close()
            key = (t["chain"], t["record"])
            scene = LiberoGoalScene(specs[hd.INDEX[t["chain"]][0]]["task_id"], substeps=t["record"])
            starts = demo_starts(cfg, a, scene) if t["chain"] == "D" else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
            if len(starts) != hd.STARTS:
                raise SystemExit(f"{t['chain']} 链的起点有 {len(starts)} 个，应为 {hd.STARTS}")
        init, desc, fixtures = starts[t["start"]]
        goal1 = kit.goals[hd.CHAINS[t["chain"]][0]]
        log = ChainLog(scene, goal1) if t["record"] else PlainLog()
        t0 = time.time()
        r = run_chain(scene, kit, t["chain"], t["arm"], t["seed"], init, fixtures, second=t["second"], seed2_offset=t["offset"], log=log)
        meta = dict(info, **r, **{k: t[k] for k in ("group", "episode", "start", "offset", "record")}, start_desc=desc, texts=list(hd.CHAINS[t["chain"]]),
                    seconds=round(time.time() - t0, 2), tau=None)
        path = out / t["file"]
        path.parent.mkdir(exist_ok=True)
        part = path.with_name(f"part{i}_{path.name}")
        np.savez_compressed(part, **log.arrays(meta))
        if path.exists():
            raise SystemExit(f"{path} 已存在，不覆盖")
        os.replace(part, path)                                      # 写完才改名：有这个文件就是这个回合跑完了
        brief = "" if batch in ("formal", "noise") else f"  r = {r['r']}，{r['steps']} 步"      # 正式批齐全之前不看任何结果
        print(f"{t['file']}{brief}  {time.time() - t0:.1f} 秒", flush=True)
    if scene is not None:
        scene.close()


# ======================================================================
# 核对
# ======================================================================
def complete(batch, regions):
    """齐全和每个记录自己前后一致 → (记录 {文件: rec}, 问题列表)。不输出任何成败。"""
    out, plan, recs, bad = BASE / batch, load_json(BASE / batch / "plan.json"), {}, []
    if plan["tasks"] != hd.tasks(batch):
        bad.append("plan.json 的清单与设计不同")
    for t in plan["tasks"]:
        p = out / t["file"]
        if not p.exists():
            bad.append(f"{t['file']} 没有")
            continue
        rec = hs.load(p)
        m = rec["meta"]
        want = {**{k: t[k] for k in ("group", "chain", "arm", "episode", "start", "seed", "second", "offset", "record")}, "git_commit": plan["commit"],
                "git_dirty": False, "ckpt_sha256": hd.CKPT_SHA256, "ema": hd.CKPT_EMA, "batch": batch}
        bad += [f"{t['file']}：{k} = {m[k]}，应为 {v}" for k, v in want.items() if m[k] != v]
        if t["record"]:
            bad += [f"{t['file']}：{x}" for x in hs.self_check(rec, regions)]
        recs[t["file"]] = rec
    return recs, bad


def reach(rec):
    """公共前缀比到第几步：报出步；没报的到第 300 步。"""
    return rec["meta"]["r"] if rec["meta"]["r"] is not None else hs.MAX_STEPS


def arm_prefixes(recs, batch):
    """同一条链、同一回合，任意两支的公共前缀（到较早的那个 r，含第 r 步的动作和 s_r）逐位相同 → (对数, 比过的步数, 不同的列表)。"""
    b, n, steps, bad = hd.BATCHES[batch], 0, 0, []
    for c in hd.CHAINS:
        for ep in range(b["n"]):
            R = [(a, recs[f"steps/{c}_{a}_ep{ep:03d}.npz"]) for a in b["arms"]]
            for i, (a1, x) in enumerate(R):
                for a2, y in R[i + 1:]:
                    k = min(reach(x), reach(y))
                    d = hs.prefix_diff(x, y, k, hs.CHAIN_KEYS)
                    n, steps = n + 1, steps + k
                    bad += [[c, ep, a1, a2, k, d]] if d else []
    return n, steps, bad


def verify_check():
    regions = load_json(REGIONS_PATH)["instructions"]
    recs, bad0 = complete("check", regions)
    res = {"complete": {"episodes": len(recs), "problems": bad0}}
    if bad0:
        return finish_check(res, [("齐全与自洽", False, bad0[:5])])
    # 1. 报出步   2. 与 V2.1 的公共前缀
    report, steps1, bad1, bad2, table = {(c, a): 0 for c in hd.CHAINS for a in hd.ARMS}, 0, [], [], []
    for c in hd.CHAINS:
        for ep in range(hd.BATCHES["check"]["n"]):
            old = load_record(V21.format(k=hd.INDEX[c][0], ep=ep))
            m0 = json.loads(str(old["meta"]))
            first = cs.first_reports(old)
            for a, name in (("p10", cs.P10), ("p20", cs.P20), ("b", cs.B)):
                rec = recs[f"steps/{c}_{a}_ep{ep:03d}.npz"]
                m, w = rec["meta"], first[name]
                w = w if w is not None and w <= hs.MAX_STEPS else None
                report[c, a] += m["r"] is not None
                table.append([c, ep, a, w, m["r"]])
                if m["r"] != w or (m["seed"], m["start_desc"], m["ckpt_sha256"]) != (m0["seed"], m0["start"], m0["ckpt_sha256"]):
                    bad1.append([c, ep, a, w, m["r"]])
                k = reach(rec)
                d = hs.prefix_diff(rec, old, k)
                steps1 += k
                bad2 += [[c, ep, a, k, d]] if d else []
    count_ok = all(report[c, a] == EXPECT[c] for c, a in report)
    n3, steps3, bad3 = arm_prefixes(recs, "check")
    # 4. 关掉记录器
    n4, steps4, bad4 = 0, 0, []
    for f, rec in recs.items():
        if rec["meta"]["group"] == "off":
            on = recs[f.replace("off/", "steps/")]
            d = hs.trajectory_diff(rec, on) + [k for k in ("r", "steps", "finish", "events", "commands") if rec["meta"][k] != on["meta"][k]]
            n4, steps4 = n4 + 1, steps4 + rec["meta"]["steps"]
            bad4 += [[f, d]] if d else []
    res.update(reports={f"{c}_{a}": v for (c, a), v in report.items()}, report_table=table, v21={"episodes": len(table), "steps": steps1, "different_r": bad1, "different": bad2},
               arms={"pairs": n3, "steps": steps3, "different": bad3}, recorder={"episodes": n4, "steps": steps4, "different": bad4})
    return finish_check(res, [
        ("齐全与自洽", True, f"{len(recs)} 个记录"),
        ("1. 报出步与 V2.1 离线首报相同", not bad1 and count_ok, f"{len(table)} 回合，不同 {len(bad1)}；各支报出 " + "，".join(f"{c} {hd.NAMES[a]} {v}/20" for (c, a), v in report.items())),
        ("2. 与 V2.1 记录的公共前缀逐位相同", not bad2, f"{len(table)} 回合、{steps1} 步，不同 {len(bad2)}"),
        ("3. 任意两支的公共前缀逐位相同", not bad3, f"{n3} 对、{steps3} 步，不同 {len(bad3)}"),
        ("4. 关掉记录器轨迹不变", not bad4, f"{n4} 回合、{steps4} 步，不同 {len(bad4)}")])


def finish_check(res, items):
    res["items"] = [[a, bool(b), c] for a, b, c in items]
    res["passed"] = all(b for _, b, _ in items)
    lines = ["# 核对批", "", *hs.table(["项", "结果", "说明"], [[a, "通过" if b else "**不通过**", c] for a, b, c in items])]
    return write("check", res, lines, res["passed"])


def write(name, res, lines, ok, out=None):
    """写到 out（缺省是这一批自己的目录），不覆盖已有的结果。"""
    out = Path(out) if out else BASE / name
    files = {out / f"{name}.json": json.dumps(res, ensure_ascii=False, indent=1), out / f"{name}.md": "\n".join(lines) + "\n"}
    for p in files:
        if p.exists():
            raise SystemExit(f"{p} 已存在，不覆盖")
    out.mkdir(parents=True, exist_ok=True)
    for p, text in files.items():
        p.write_text(text)
    print("\n".join(lines))
    return ok


def v21_starts(chain, start):
    """V2.1 的 P1 同指令、同起点编号的全部 4 个记录的起点。只取第 0 行、设施和来源，不读后面的步；测试半边 2026-12-25 已按冻结稿打开过。"""
    k, out = hd.INDEX[chain][0], []
    for ep in range(start, 4 * hd.STARTS, hd.STARTS):
        with np.load(V21_ALL.format(k=k, ep=ep, half="dev" if is_dev(ep) else "test", part=ep // 100)) as z:
            m = json.loads(str(z["meta"]))
            if (m["episode"], m["instr"]) != (ep, k):
                raise SystemExit(f"V2.1 的记录对不上：{k} {ep}")
            out.append(hx.start_of({"flat": z["flat"][:1], "meta": m, **{f: z[f] for f in hx.FIXTURES}}))
    return out


def start_item(res):
    return ("起点与 V2.1 的 P1 逐位相同（D 链连设施位姿）", not res["bad"],
            f"{res['episodes']} 回合，每个对同起点的 4 个记录，共 {res['compared']} 次；核到的起点 " + "，".join(f"{c} {n} 个" for c, n in res["starts"].items()) + f"；不同 {len(res['bad'])}")


def item_table(items):
    return hs.table(["项", "结果", "说明"], [[a, "通过" if b else "**不通过**", c] for a, b, c in items])


def verify_baseline(out=None):
    regions = load_json(REGIONS_PATH)["instructions"]
    recs, bad0 = complete("baseline", regions)
    main = {f: r for f, r in recs.items() if f.startswith("steps/")}
    bad1, n1, steps1 = [], 0, 0
    for f, rec in recs.items():
        if f.startswith("repeat/"):
            one = main[f.replace("repeat/", "steps/")]
            n = rec["meta"]["steps"]
            d = hs.prefix_diff(rec, one, n, hs.CHAIN_KEYS) + hs.trajectory_diff(rec, one)
            d += [k for k in ("r", "r2", "steps", "finish", "success", "events", "commands", "start_checks") if rec["meta"][k] != one["meta"][k]]
            n1, steps1 = n1 + 1, steps1 + n
            bad1 += [[f, sorted(set(d))]] if d else []
    rows = [hx.row_of(r) for r in main.values()]
    st = hx.starts(list(recs.values()), v21_starts)
    g = hs.gate(rows, hd.GATE_HANDOFF, hd.GATE_SECOND)
    ok = not bad0 and not bad1 and not st["bad"] and all(x["passed"] for x in g.values())
    lines = ["# 基线批（十步）", "", *item_table([
        ("齐全与自洽", not bad0, f"{len(recs)} 个记录，问题 {len(bad0)} {bad0[:3] if bad0 else ''}"),
        ("整条重跑逐位相同", not bad1, f"{n1} 回合、{steps1} 步，不同 {len(bad1)}"),
        start_item(st),
        *((f"{c} 链门槛", x["passed"],
           f"交接 {x['handoff']}/{x['n']}（要 ≥ {hd.GATE_HANDOFF}），其中第二段报完成 {x['second']}/{x['handoff']}" + (f" = {x['rate']:.1%}" if x["handoff"] else "") + f"（要 ≥ {hd.GATE_SECOND:.0%}）")
          for c, x in g.items())]), *hs.report(rows), *EXTRA_HEAD, *hx.report(rows, hx.identity(main.values())), *cost(main)]
    lines += [f"Claude 预测 1（两条链交接后第二段完成都 ≥ 90%）：{'成立' if all(x['handoff'] and x['rate'] >= 0.9 for x in g.values()) else '不成立'}。"]
    return write("baseline", {"problems": bad0, "repeats": {"episodes": n1, "steps": steps1, "different": bad1}, "starts": st, "gate": g, "gate_passed": ok, "rows": rows}, lines, ok, out)


def cost(main):
    """按基线批实测的每回合步数、速度、文件大小，估正式批和噪声诊断。"""
    q = [json.loads(x) for x in open(BASE / "baseline" / "queue.jsonl")]
    every = [hs.load(BASE / "baseline" / t["file"])["meta"] for t in hd.tasks("baseline")]
    steps, wall, jobs = sum(m["steps"] for m in every), sum(x["wall"] for x in q), q[-1]["jobs"]
    size = sum((BASE / "baseline" / t["file"]).stat().st_size for t in hd.tasks("baseline"))
    speed = steps / sum(m["seconds"] for m in every)                # 单个进程在 jobs 个并发下的速度，不含载入
    load = wall - max(sum(m["seconds"] for m in every) / jobs, 0)   # 载入模型、建场景、收尾的时间，约数
    mean = {c: np.mean([r["meta"]["steps"] for r in main.values() if r["meta"]["chain"] == c]) for c in hd.CHAINS}
    body = []
    for b in ("formal", "noise"):
        n = {c: sum(t["chain"] == c for t in hd.tasks(b)) for c in hd.CHAINS}
        s = sum(n[c] * mean[c] for c in n)
        body.append([hd.BATCHES[b]["name"], sum(n.values()), f"{s:,.0f}", f"{(s / speed / jobs + load) / 60:.1f} 分钟", f"{s * size / steps / 2 ** 20:,.0f} MB"])
    return ["### 开销估算（按基线批实测）", "", f"基线批连重跑 {len(every)} 回合、{steps} 步，{jobs} 个进程并发共 {wall:.0f} 秒，{size / 2 ** 20:.1f} MB；每个进程每秒 {speed:.0f} 步，"
            f"每回合平均 S {mean['S']:.0f} 步、D {mean['D']:.0f} 步。", "", *hs.table(["批次", "回合", "步数", f"时间（{jobs} 并发）", "磁盘"], body)]


def verify_formal():
    """顺序是写死的：两批齐全与自洽 → 四条逐位核对 → 读结果。有一条不过就停，不输出成败，也不写报表。"""
    regions, recs, bad = load_json(REGIONS_PATH)["instructions"], {}, []
    for b in ("formal", "noise"):
        if not (BASE / b / "plan.json").exists():
            raise SystemExit(f"{hd.BATCHES[b]['name']}还没有跑：两批都齐全之后才出表")
        recs[b], x = complete(b, regions)
        bad += [f"{b}/{y}" for y in x]
    commits = {load_json(BASE / b / "plan.json")["commit"] for b in recs}
    bad += [f"两批不是同一个提交：{sorted(commits)}"] if len(commits) != 1 else []
    total = {b: sum(r["meta"]["steps"] for r in v.values()) for b, v in recs.items()}
    items = [("5. 两批齐全与自洽", not bad, "，".join(f"{hd.BATCHES[b]['name']} {len(v)} 个记录、{total[b]} 步" for b, v in recs.items()) + f"，问题 {len(bad)}")]
    if bad:
        return refuse(items, {"5": bad})
    F, N = list(recs["formal"].values()), list(recs["noise"].values())
    n6, s6, bad6 = arm_prefixes(recs["formal"], "formal")
    n7, s7, bad7 = hx.same_step(F)
    n8, s8, bad8, handed, changed = hx.noise_prefix(F, N)
    st = hx.starts(F + N, v21_starts)
    items += [("6. 三支两两的公共前缀逐位相同", not bad6, f"{n6} 对、{s6} 步，不同 {len(bad6)}"),
              ("7. 两支同一步交接的，整条轨迹逐位相同", not bad7, f"{n7} 对、{s7} 步，不同 {len(bad7)}"),
              ("8. 噪声诊断到移位结束与正式批的十步逐位相同", not bad8, f"{n8} 回合、{s8} 步，不同 {len(bad8)}；交接了的 {handed} 个里，之后的轨迹确实变了的 {changed} 个"),
              ("9. " + start_item(st)[0], *start_item(st)[1:])]
    if set(st["starts"].values()) != {hd.STARTS}:
        st["bad"].append(["起点没有核满", st["starts"]])
        items[-1] = (items[-1][0], False, items[-1][2])
    if not all(ok for _, ok, _ in items):
        return refuse(items, {"6": bad6, "7": bad7, "8": bad8, "9": st["bad"]})
    rows, noise = [hx.row_of(r) for r in F], [hx.row_of(r) for r in N]
    lines, comp = hs.formal_report(rows, noise)
    flips, same = hs.flips(rows, noise), hx.identity(F)
    lines = ["# 正式批与噪声诊断", "", *item_table(items), *lines, *EXTRA_HEAD, *hx.report(rows, same), *hx.pair_report(rows, comp, flips)]
    res = {"checks": [[a, bool(b), c] for a, b, c in items], "commit": commits.pop(), "comparisons": comp, "flips": flips, "predictions": hs.predictions(rows),
           "arrive_pairs": hx.arrive_pairs(rows), "same_time_pairs": hx.same_time_pairs(rows), "identity": same, "rows": rows, "noise_rows": noise}
    return write("formal", res, lines, True)


def refuse(items, bad):
    """核对没过：只说哪一条、哪些回合，不碰成败。"""
    print("\n".join(item_table(items)))
    for k, v in bad.items():
        for x in v:
            print(f"第 {k} 条：{x}")
    print("核对没有全过，先不读结果，没有写任何报表")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "worker"):
        p = sub.add_parser(name)
        p.add_argument("batch", choices=tuple(hd.BATCHES))
        if name == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        else:
            p.add_argument("--jobs", type=int, default=8)
        p.add_argument("--jingqi_approved", action="store_true")     # 正式批和噪声诊断要 Jingqi 另行批准
    p = sub.add_parser("verify")
    p.add_argument("batch", choices=("check", "baseline", "formal"))
    p.add_argument("--out", help="只对 baseline：报表写到这个新目录")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "run":
        run(a.batch, a.jobs, a.jingqi_approved)
    elif a.cmd == "worker":
        worker(a.batch, a.i, a.n, a.jingqi_approved)
    else:
        if a.out and a.batch != "baseline":
            ap.error("--out 只对 verify baseline 有用")
        sys.exit(0 if {"check": verify_check, "baseline": lambda: verify_baseline(a.out), "formal": verify_formal}[a.batch]() else 1)


if __name__ == "__main__":
    main()
