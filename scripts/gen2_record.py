"""二代 V2.1 小规模补录的工具：作业清单、并发运行、完整性检查、标签（设计见 docs/gen2/recording_v2_1.md）。

    python scripts/gen2_record.py plan smoke            # → runs/gen2_v2_1/smoke/plan.json（a：记录关；b：记录开、延续 60 步；各 50 回合）
    python scripts/gen2_record.py plan a1 | a2          # → runs/gen2_v2_1/{a1,a2}/plan.json（1,200 / 532 回合）
    python scripts/gen2_record.py run <plan.json> [--jobs 8] [--variant a]     # 跑还没有结果的作业；要求已跟踪的文件没有未提交改动
    python scripts/gen2_record.py check <plan.json>     # 齐全、数组长度、缺失、NaN、与参照（E1 / 旧评估）是否一致
    python scripts/gen2_record.py smoke_check           # 试跑的 a ~ d 四项核对（只有开发半边）
    python scripts/gen2_record.py timing                # 同一组 10 个回合，单进程依次跑：记录关、记录开、记录开 + 延续
    python scripts/gen2_record.py labels <plan.json> [--criteria <判据文件>] [--out <json>]   # 逐回合的标签 → labels_dev.json（或 labels_all.json），不覆盖

起点编号 = 回合编号 % 50：0~24 是开发半边，25~49 是测试半边。
测试半边封存：labels 默认不打开它（只报有多少个没处理）；要显式给 --criteria（冻结的判据文件，哈希写进输出）才打开。
check 可以读测试半边，但只输出回合数、长度、缺失、NaN、与参照是否一致的个数，不输出接触、事件、成功数。
逐步记录由 eval_libero.py --record_steps 写，这里只读结果文件，不载入 LIBERO。
"""
import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import place_labels as pl
from cerebel.provenance import sha256_file

BASE = Path("runs/gen2_v2_1")
E1 = Path("runs/demogen/e1_v2")
BOWL, EXTEND, STARTS, DEV = "akita_black_bowl_1", 60, 50, 25
P1 = {"id": "P1", "ckpt": "runs/libero/names_aug_objaug/ep0100.pt", "ema": None, "control": "delta",
      "sha256": "d2e15a41b00d8f4d942ddcf367572d1fde95cae9356ce9e75dae5ee396447a27"}
P1_REF = {4: "runs/libero/names_aug_objaug/eval_ep0100_n50_s0/results.json", 1: "runs/libero/names_aug_objaug/exp3_i1_base/results.json"}
A1_MODELS = ("P1", "C1_s0", "C3_s0")
CABINET_XML = "third_party/LIBERO/libero/libero/assets/articulated_objects/wooden_cabinet.xml"
# 试跑的 50 个回合与预期（设计提示词给定）：回合:τ，F = 跑满 300 步失败
SMOKE = {("P1", 4): "0:105 1:124 7:118 12:145 23:119", ("P1", 1): "0:83 1:F 7:87 12:91 23:87",
         ("C1_s0", 4): "0:99 1:150 7:106 12:105 23:109", ("C1_s0", 1): "0:87 1:81 7:88 12:86 23:86",
         ("C3_s0", 4): "0:103 1:F 7:104 12:118 23:102", ("C3_s0", 1): "0:86 1:83 7:87 12:85 23:87",
         ("C5_s0", 4): "3:F 6:F 12:F 17:F 21:F", ("C5_s0", 1): "5:F 15:F 21:F 118:F 119:F",
         ("C6_s1", 4): "12:F 17:F 60:F 62:F 67:F", ("C6_s1", 1): "18:F 61:F 101:F 107:F 116:F"}
A2_EXPECT = {"C1_s1": (34, 3), "C1_s2": (21, 2), "C2_s0": (24, 4), "C2_s1": (26, 0), "C2_s2": (33, 4), "C3_s1": (22, 4), "C3_s2": (12, 2),
             "C4_s0": (26, 3), "C4_s1": (57, 12), "C4_s2": (27, 8), "C5_s0": (34, 8), "C5_s1": (27, 4), "C5_s2": (28, 6),
             "C6_s0": (20, 13), "C6_s1": (23, 16), "C6_s2": (18, 11)}   # 各模型 #4 / #1 的失败数


def load(path):
    with open(path) as f:
        return json.load(f)


def is_dev(ep):
    return ep % STARTS < DEV


def models():
    m = {x["id"]: {**{k: x[k] for k in ("id", "ckpt", "sha256", "ema")}, "control": "absolute"} for x in load(E1 / "plan.json")["models"]}
    return {"P1": P1, **m}


def e1_dir(model, k):
    """E1 原位作业的结果目录（重试过的取 _retry1）。"""
    st = load(E1 / "queue_state.json")["jobs"]
    j = next(j for j in load(E1 / "plan.json")["jobs"] if j["model"] == model and j["cond"] == "insitu" and j["k"] == k)
    return Path(j["out"] + ("_retry1" if st[j["name"]].get("attempt", 0) else ""))


def ref_path(model, k):
    return Path(P1_REF[k]) if model == "P1" else e1_dir(model, k) / "results.json"


def episodes_of(path, k):
    return {e["episode"]: e for r in load(path)["per_instruction"] if r["index"] == k for e in r["episodes"]}


# ======================================================================
# 清单与运行
# ======================================================================
def job(m, k, eps, out, record, variant=None):
    args = ["--ckpt", m["ckpt"], "--expect_sha256", m["sha256"], *(["--expect_ema", m["ema"]] if m["ema"] else []),
            "--instr", str(k), "--episode_list", ",".join(map(str, eps)), "--seed", "0", "--videos", "0", "--control", m["control"]]
    if m["control"] == "absolute" and k == 1:                       # 照 E1：#1 记首次合爪事件
        args += ["--record_events", BOWL]
    if record:
        args += ["--record_steps", "--extend", str(EXTEND)]
    return {"name": out.name if variant is None else f"{variant}/{out.name}", "model": m["id"], "k": k, "episodes": eps, "record": record,
            "variant": variant, "out": str(out), "args": args, "sha256": m["sha256"], "ema": m["ema"]}


def make_plan(what):
    M, root, jobs = models(), BASE / what, []
    if what == "smoke":
        for v in "ab":
            for (m, k), s in SMOKE.items():
                jobs.append(job(M[m], k, [int(x.split(":")[0]) for x in s.split()], root / v / f"{m}_i{k}", v == "b", v))
    elif what == "a1":                                              # 两个半边分开存，每份 50 回合
        for m in A1_MODELS:
            for k in (4, 1):
                for half, dev in (("dev", True), ("test", False)):
                    eps = [e for e in range(200) if is_dev(e) == dev]
                    for i in (0, 50):
                        jobs.append(job(M[m], k, eps[i:i + 50], root / f"{m}_i{k}_{half}{i // 50}", True))
    else:                                                           # a2：E1 其余 16 个模型的全部失败
        n = Counter()
        for m, want in A2_EXPECT.items():
            for k, w in zip((4, 1), want):
                fail = sorted(i for i, e in episodes_of(ref_path(m, k), k).items() if not e["success"])
                if len(fail) != w:
                    raise SystemExit(f"{m} #{k} 的失败数 {len(fail)}，应为 {w}")
                n.update((k, is_dev(i)) for i in fail)
                if fail:
                    jobs.append(job(M[m], k, fail, root / f"{m}_i{k}", True))
        got = [len(jobs), *(n[x] for x in ((4, True), (4, False), (1, True), (1, False)))]
        if got != [31, 212, 220, 52, 48]:
            raise SystemExit(f"A2 清单不符：{got}")
    root.mkdir(parents=True, exist_ok=True)
    p = root / "plan.json"
    if p.exists():
        raise SystemExit(f"{p} 已存在，不覆盖")
    total = sum(len(j["episodes"]) for j in jobs)
    p.write_text(json.dumps({"what": what, "extend": EXTEND, "n_jobs": len(jobs), "episodes_total": total, "jobs": jobs}, ensure_ascii=False, indent=1))
    print(f"{p}：{len(jobs)} 个作业，{total} 回合")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def spawn(args, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CEREBEL_TRACE=f"{out}.trace", PYTHONNOUSERSITE="1")
    with open(f"{out}.log", "w") as log:
        return subprocess.Popen([sys.executable, "-u", "scripts/eval_libero.py", *args, "--out", str(out)], env=env, stdout=log, stderr=subprocess.STDOUT)


def require_clean():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("有未提交的改动：先提交再跑，逐步记录里的运行版本才说得清")
    return git("rev-parse", "HEAD")


def run(plan_path, n_jobs, variant):
    head, plan = require_clean(), load(plan_path)
    todo = [j for j in plan["jobs"] if (variant is None or j["variant"] == variant) and not (Path(j["out"]) / "results.json").exists()]
    part = [j["name"] for j in todo if Path(j["out"]).exists() or Path(j["out"] + ".trace").exists()]
    if part:
        raise SystemExit(f"这些作业留有不完整的输出，先查原因、人工处理：{part}")
    t_all, live, bad = time.time(), {}, []
    todo.sort(key=lambda j: -len(j["episodes"]))
    log = open(Path(plan_path).parent / "queue.jsonl", "a", buffering=1)
    while todo or live:
        while todo and len(live) < n_jobs:
            j = todo.pop(0)
            live[j["name"]] = (spawn(j["args"], j["out"]), j, time.time())
        for name, (p, j, t0) in list(live.items()):
            if p.poll() is None:
                continue
            ok = p.returncode == 0 and (Path(j["out"]) / "results.json").exists()
            log.write(json.dumps({"job": name, "ok": ok, "code": p.returncode, "seconds": round(time.time() - t0, 1), "commit": head,
                                  "episodes": len(j["episodes"]), "variant": j["variant"]}) + "\n")
            print(f"{'完成' if ok else '失败'} {name} {time.time() - t0:.0f} 秒", flush=True)
            bad += [] if ok else [name]
            del live[name]
        time.sleep(0.2)
    wall = round(time.time() - t_all, 1)
    log.write(json.dumps({"wall": wall, "jobs": n_jobs, "variant": variant, "failed": bad}) + "\n")
    print(f"总计 {wall} 秒，失败 {bad}")
    sys.exit(1 if bad else 0)


def timing():
    """单进程依次跑同一组 10 个回合（C1_s0 的 #4、#1 各 5 个）。"""
    head, m, root = require_clean(), models()["C1_s0"], BASE / "smoke" / "timing"
    base = ["--ckpt", m["ckpt"], "--instr", "4,1", "--episode_list", "0,1,7,12,23", "--seed", "0", "--videos", "0", "--control", "absolute",
            "--record_events", BOWL]
    rows = []
    for name, extra in (("off", []), ("rec", ["--record_steps"]), ("rec_ext", ["--record_steps", "--extend", str(EXTEND)])):
        t0 = time.time()
        if spawn(base + extra, root / name).wait():
            raise SystemExit(f"{name} 失败，见 {root / name}.log")
        r = load(root / name / "results.json")
        steps = sum(e["steps"] + ((e.get("extension") or {}).get("steps", 0)) for q in r["per_instruction"] for e in q["episodes"])
        secs = [float(x.split("s  ")[0].split()[-1]) for x in open(f"{root / name}.log") if x.startswith("#")]
        size = sum(f.stat().st_size for f in (root / name).glob("steps/*.npz"))
        rows.append({"name": name, "wall": round(time.time() - t0, 1), "episode_seconds": sum(secs), "steps": steps, "npz_bytes": size, "commit": head})
        print(rows[-1], flush=True)
    (root / "timing.json").write_text(json.dumps(rows, indent=1))


# ======================================================================
# 核对
# ======================================================================
def done(plan):
    for j in plan["jobs"]:
        p = Path(j["out"]) / "results.json"
        yield j, (load(p) if p.exists() else None)


def expected_lengths(T):
    """各数组第一维应有的长度（没列出的不查）。"""
    return lambda key: T + 1 if key.startswith("state_") or key == "flat" else T if key.startswith(("action_", "goal_", "pred")) or key in (
        "contact_mask", "gripper_action") else None


def check_npz(path, j, e, extend):
    """一个逐步记录的完整性 → 问题列表（只含长度、缺失、NaN、身份，不含接触与事件）。"""
    if not path.exists():
        return ["没有文件"], None
    bad = []
    with np.load(path) as z:
        m = json.loads(str(z["meta"]))
        T = e["steps"] + (extend if e["success"] else 0)
        want = expected_lengths(T)
        need = {"flat", "action_policy", "action_cmd", "goal_pos", "goal_ori", "gripper_action", "pred", "pred_obj_pos", "pred_site_pos",
                "pred_site_mat", "contact_mask", "contact_bodies", "contact_class", "fixture_names", "fixture_pos", "fixture_quat",
                *(f"state_{s}" for s in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos"))}
        bad += [f"缺 {k}" for k in sorted(need - set(z.files))]
        for k in z.files:
            a = z[k]
            if want(k) is not None and len(a) != want(k):
                bad.append(f"{k} 长度 {len(a)}，应为 {want(k)}")
            if a.dtype.kind == "f" and not np.isfinite(a).all():
                bad.append(f"{k} 有 NaN")
        if z["flat"].shape[1] != 79:
            bad.append("flat 不是 79 维")
        bad += [f"标为缺失 {x}" for x in m["missing"]]
        if (m["ckpt_sha256"], m["episode"], m["seed"], m["instr"]) != (j["sha256"], e["episode"], e["seed"], j["k"]) or (j["ema"] and m["ema"] != j["ema"]):
            bad.append("身份不符")
        if m["git_dirty"]:
            bad.append("运行时有未提交改动")
        return bad, m["git_commit"]


def check(plan_path):
    plan = load(plan_path)
    n, prob, commits = defaultdict(Counter), [], Counter()
    for j, r in done(plan):
        if r is None:
            prob.append([j["name"], None, "没有结果"])
            continue
        got = {e["episode"]: e for e in r["per_instruction"][0]["episodes"]}
        ref = episodes_of(ref_path(j["model"], j["k"]), j["k"])
        if sorted(got) != sorted(j["episodes"]):
            prob.append([j["name"], None, "回合不齐"])
        for i, e in got.items():
            c = n[j["model"], j["k"], "开发" if is_dev(i) else "测试"]
            c["回合"] += 1
            if i in ref:
                same = (e["success"], e["steps"], e["seed"], e["start"]) == tuple(ref[i][q] for q in ("success", "steps", "seed", "start"))
                c["与参照相同" if same else "与参照不同"] += 1
                if not same:
                    prob.append([j["name"], i, "success / steps 与参照不同"])
            else:
                c["没有参照"] += 1
            if j["record"]:
                bad, commit = check_npz(Path(j["out"]) / e["steps_file"], j, e, plan["extend"])
                c["记录完整"] += not bad
                commits[commit] += 1
                prob += [[j["name"], i, b] for b in bad]
    for k, c in sorted(n.items()):
        print(k, dict(c))
    print("合计", dict(sum(n.values(), Counter())), "运行版本", dict(commits))
    print(f"问题 {len(prob)} 个", prob[:20])
    out = Path(plan_path).parent / "check.json"
    out.write_text(json.dumps({"counts": {"/".join(map(str, k)): dict(c) for k, c in sorted(n.items())}, "commits": commits, "problems": prob}, ensure_ascii=False, indent=1))
    return not prob


def traces(path):
    """逐步摘要 → {reset 行里的种子: [行]}。"""
    out = {}
    for line in open(path):
        if line.startswith("reset"):
            cur = out.setdefault(line.split()[1], [])
            assert not cur, f"{path}：种子重复"
        cur.append(line)
    return out


def region_size(name="top_region"):
    return np.array(next(s for s in ET.parse(CABINET_XML).getroot().iter("site") if s.get("name") == name).get("size").split(), float)


def smoke_check():
    """试跑的 a ~ d。任何一项不同都列出来，退出码 1。"""
    plan = load(BASE / "smoke" / "plan.json")
    R = {(j["variant"], j["model"], j["k"]): (j, {e["episode"]: e for e in r["per_instruction"][0]["episodes"]}) for j, r in done(plan) if r}
    n, bad, rows = Counter(), [], []

    def ok(what, cond, where):
        n[what, bool(cond)] += 1
        if not cond:
            bad.append([what, where])
    size = region_size()
    for (m, k), table in SMOKE.items():
        (ja, A), (jb, B) = R["a", m, k], R["b", m, k]
        ref = episodes_of(ref_path(m, k), k)
        ta, tb = traces(ja["out"] + ".trace"), traces(jb["out"] + ".trace")
        te = traces(f"{e1_dir(m, k)}.trace") if m != "P1" and k == 1 else {}
        for q in table.split():
            i, t = int(q.split(":")[0]), q.split(":")[1]
            a, b, w = A[i], B[i], f"{m} #{k} 回合 {i}"
            assert is_dev(i)
            ok("a 与表相同", (str(a["steps"]) if a["success"] else "F") == t and (a["success"] or a["steps"] == 300), w)
            if m == "P1":                                           # 旧评估没有 control 等字段：比两边都有的
                ok("a 与旧评估相同（共有字段）", all(a[x] == ref[i][x] for x in a if x in ref[i] and x != "video"), w)
            else:
                ok("a 与 E1 逐字段相同", a == ref[i], w)
            ok("b 的 τ 快照与 a 逐字段相同", {x: v for x, v in b.items() if x not in ("extension", "steps_file")} == a, w)
            s = f"seed={a['seed']}"
            ok("b 的逐步摘要到 τ 为止与 a 相同", len(ta[s]) == a["steps"] + 1 and tb[s][:a["steps"] + 1] == ta[s], w)
            ok("b 的延续步数", len(tb[s]) == len(ta[s]) + (EXTEND if a["success"] else 0)
               and (b["extension"] or {}).get("steps") == (EXTEND if a["success"] else None), w)
            if te:
                ok("a 的逐步摘要与 E1 相同（#1）", ta[s] == te[s], w)
            path = Path(jb["out"]) / b["steps_file"]
            pb, _ = check_npz(path, jb, b, EXTEND)
            ok("b 的记录完整", not pb, f"{w} {pb}")
            with np.load(path) as z:
                rec = {x: z[x] for x in z.files}
            last = (rec["contact_mask"] >> np.uint32(24)) & 1       # 第 25 个子步
            cls = rec["contact_class"]
            if a["success"]:
                ok("记录里谓词首次为真的步 = τ", np.flatnonzero(rec["pred"])[0] + 1 == a["steps"], w)
            else:
                ok("失败回合谓词从未为真", not rec["pred"].any(), w)
            if k == 1 and m in ("C1_s0", "C3_s0"):
                hit = np.flatnonzero(last[:, np.isin(cls, pl.HANDS)].any(1)) + 1
                tc, ev = b["events"]["t_c"], b["events"]["t_contact"]
                first = int(hit[0]) if len(hit) else None
                rows.append({"where": w, "mask_first": first, "t_contact": ev, "t_c": tc})
                if tc in (first, ev):
                    n["c 首次接触落在合爪那一步，不比"] += 1
                else:
                    ok("c 首次接触 = t_contact", first == ev, w)
            if k == 1 and a["success"]:
                ok("c τ 那一步第 25 个子步碗碰着炉子", last[a["steps"] - 1, cls == "flat_stove_1"].any(), w)
            if k == 4:
                same = pl.in_box(rec["pred_obj_pos"], rec["pred_site_pos"], rec["pred_site_mat"], size) == rec["pred"]
                n["d 步数"] += len(same)
                ok("d 每一步 In 与谓词相同", same.all(), w)
    for x, c in n.items():
        print(x if isinstance(x, str) else f"{'相同 / 通过' if x[1] else '不同 / 不通过'}  {x[0]}", c)
    for r in rows:
        print("  ", r)
    print("不通过", bad)
    (BASE / "smoke" / "smoke_check.json").write_text(json.dumps({"counts": {str(k): v for k, v in n.items()}, "contact": rows, "failed": bad}, ensure_ascii=False, indent=1))
    return not bad


# ======================================================================
# 标签
# ======================================================================
def label_episode(path):
    with np.load(path) as z:
        rec = {k: z[k] for k in z.files}
    tau = pl.meta_of(rec)["tau"]
    return {"tau": tau, "T": len(rec["pred"]), "segments": pl.hold_segments(rec), "one_sided": pl.one_sided_segments(rec), "settle": pl.settle_summary(rec),
            "hand_at_tau": None if tau is None else pl.hand_at(rec, tau)}


def labels(plan_path, criteria, out=None):
    """逐回合标签。测试半边默认不打开；给了冻结的判据文件才处理，并记下它的哈希。"""
    if criteria is not None and not Path(criteria).is_file():
        raise SystemExit(f"判据文件不存在：{criteria}")
    out = Path(out) if out else Path(plan_path).parent / ("labels_dev.json" if criteria is None else "labels_all.json")
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖；换一个 --out")
    rows, sealed = [], 0
    for j, r in done(load(plan_path)):
        if r is None or not j["record"]:
            continue
        for e in r["per_instruction"][0]["episodes"]:
            if not is_dev(e["episode"]) and criteria is None:
                sealed += 1
                continue
            rows.append({"model": j["model"], "k": j["k"], "episode": e["episode"], "start": e["episode"] % STARTS, "dev": is_dev(e["episode"]),
                         **label_episode(Path(j["out"]) / e["steps_file"])})
    out.write_text(json.dumps({"criteria": criteria and {"path": criteria, "sha256": sha256_file(criteria)}, "sealed_not_opened": sealed, "episodes": rows},
                              ensure_ascii=False, indent=1))
    yn = {True: "是", False: "否", None: "未知"}
    for r in rows:
        if not r["dev"]:                                            # 逐回合只打印开发半边
            continue
        s = r["settle"]
        first = "无" if s is None or s["first"] is None else f"τ+{s['first'] - s['tau']}"
        if s is None:
            lost = ""
        elif s["lost"] is True:
            lost = f"是（τ+{s['lost_step'] - s['tau']}：{'、'.join(pl.CAUSES[x] for x in s['lost_why'])}）{'，后来又稳' if s['resettled'] else ''}"
        else:
            lost = {False: "否", None: "没放稳过", pl.UNSEEN: "看不到"}[s["lost"]]
        seg = "；".join(f"{q['t0']}–{'末' if q['u'] is None else q['u'] - 1}（{q['n']} 步，开度 {'—' if q['width'] is None else format(q['width'] * 100, '.2f')}）"
                       + ("" if q["u"] is None else f"脱手 {q['u']} {q['release']}{'+零' if q['open_and_zero'] else ''}，掉落 {yn[q['drop']]}"
                             f"{'（已看到掉了）' if q['drop_seen_early'] else ''}，碰过 {'、'.join(sorted({x[1] for x in q['touched']})) or '无'}"
                             + (f"，补充甲 {yn[q['drop_a']]}（碗降 {q['bowl_fell'] * 100:.1f}、手降 {q['hand_fell'] * 100:.1f} 厘米）" if q["release"] == "close" else "")) for q in r["segments"])
        side = "；".join(f"{q['t0']}–{'末' if q['u'] is None else q['u'] - 1} 脱手 {q['release']}，掉落 {yn[q['drop']]}" for q in r["one_sided"])
        print(f"{r['model']} #{r['k']} 回合 {r['episode']}：τ {r['tau']}；持物 {seg or '无'}；" + (f"单侧夹起 {side}；" if side else "")
              + ("无 τ" if s is None else f"τ 步手碰碗 {yn[r['hand_at_tau']]}，首次放稳 {first}，τ+40 稳 {yn[s['at_main']]}，后续失稳 {lost}"))
    dev = [r["settle"] for r in rows if r["dev"] and r["settle"]]
    print(f"开发半边有 τ 的 {len(dev)} 回合：曾放稳（到 τ+40）{sum(s['by_main'] is True for s in dev)}，τ+40 仍稳 {sum(s['at_main'] is True for s in dev)}"
          f"（其中中途失稳过 {sum(s['resettled'] for s in dev)}）；后续失稳 {sum(s['lost'] is True for s in dev)}，看不到 {sum(s['lost'] == pl.UNSEEN for s in dev)}，"
          f"没放稳过 {sum(s['first'] is None for s in dev)}；掉落未知但已看到掉了的持物段 {sum(q['drop_seen_early'] for r in rows if r['dev'] for q in r['segments'])}")
    segs, side = ([q for r in rows if r["dev"] for q in r[x]] for x in ("segments", "one_sided"))
    print(f"开发半边的目标事件：原定义 {sum(q['event'] is True for q in segs)}，补充甲 {sum(q['event_a'] is True for q in segs)}；"
          f"补充乙（单侧夹起后全合掉落，另列）{sum(q['event'] is True for q in side)}，单侧夹起共 {len(side)} 段")
    print(f"{out}：{len(rows)} 回合；测试半边没有打开的 {sealed} 回合")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").add_argument("what", choices=("smoke", "a1", "a2"))
    p = sub.add_parser("run")
    p.add_argument("plan")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--variant", default=None)
    sub.add_parser("check").add_argument("plan")
    sub.add_parser("smoke_check")
    sub.add_parser("timing")
    p = sub.add_parser("labels")
    p.add_argument("plan")
    p.add_argument("--criteria", default=None)
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "plan":
        make_plan(a.what)
    elif a.cmd == "run":
        run(a.plan, a.jobs, a.variant)
    elif a.cmd == "timing":
        timing()
    elif a.cmd == "labels":
        labels(a.plan, a.criteria, a.out)
    else:
        sys.exit(0 if (check(a.plan) if a.cmd == "check" else smoke_check()) else 1)


if __name__ == "__main__":
    main()
