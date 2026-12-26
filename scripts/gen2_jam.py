"""移位卡住的诊断：只补录、不改动作，原样重现小闭环正式批 D 链十步的 53 个回合（设计、预测、读法见 docs/gen2/reposition_jam.md）。

    python scripts/gen2_jam.py list                 # 从正式批的记录推清单，与登记的对（17 个卡住、15 个起点、53 个回合、20,413 步）
    python scripts/gen2_jam.py recorder             # 核记录器：限位行、反力、力与力矩的对齐 → recorder/recorder.json；有一样不过退出码 1
    python scripts/gen2_jam.py run                  # 重现 53 个回合；记录器没有核过就拒绝；中断后用同一条命令续跑
    python scripts/gen2_jam.py verify               # 先核齐全、与正式批逐位相同、新旧互核、自洽，都过了才出表 → report/jam.json、jam.md

输出在 runs/gen2_jam/：plan.json、steps/D_p10_ep<回合>.npz（小闭环的逐步记录 + jam_ 开头的手臂子步记录）、worker<i>.log。不覆盖已有的。
种子、起点、设施、策略、第二段都与正式批的十步相同；动作完全由原来的运行时发出，这里只在 sim.step 前后读数（envs/libero/armlog.py）。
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
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import jam_stats as js

BASE, FORMAL = Path("runs/gen2_jam"), Path("runs/gen2_handoff/formal/steps")
PROBE_EPISODES, PROBE_STEPS = (37, 1), 3                            # 核对齐：D 37、D 1，交接之后各 3 步 = 75 个子步
HINGE = """<mujoco><option timestep="0.002" gravity="0 0 -9.81"/><worldbody><body><joint name="h" axis="0 1 0" limited="true" range="-0.5 0.4" damping="0.5"/>
<geom type="sphere" size="0.02" pos="0.3 0 0" mass="1.5" contype="0" conaffinity="0"/></body></worldbody><actuator><motor joint="h"/></actuator></mujoco>"""


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def load_json(p):
    return json.loads(Path(p).read_text())


def need_clean():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("有未提交的改动：先提交再跑，记录里的运行版本才说得清")


def the_list():
    """从正式批推清单，与登记的不一样就停 → 53 个任务。"""
    metas = {}
    for e in range(hd.BATCHES["formal"]["n"]):
        metas[e] = js.meta_of(FORMAL / f"D_p10_ep{e:03d}.npz")
    stuck, starts, eps, steps = js.episode_list(metas)
    if (stuck, starts, len(eps), steps) != (js.STUCK, js.STARTS_, js.N_EPISODES, js.N_STEPS):
        raise SystemExit(f"推出来的清单与登记的不同：卡住 {stuck}；起点 {starts}；{len(eps)} 个、{steps} 步")
    return js.jam_tasks(eps)


# ======================================================================
# 一个进程里的模型、场景、起点（与 gen2_handoff.py 同一办法；脚本之间不互相导入，所以另写，结果由 verify 与正式批逐位核对）
# ======================================================================
def demo_starts(cfg, a, scene):
    """D 链的起点：任务 3 示教在 split_frame 时刻的状态，连设施位姿一起 → [(扁平状态, 说明, 设施位姿)]。"""
    import h5py

    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.envs.libero.specs import COMPOSITE_TASK
    segments, _, _ = load_segments(cfg)
    _, val = split_by_demo(segments, a.n_val_demos, a.split_seed)   # 只用来注明来源
    val_demos = {s["demo"] for s in val if s["task"] == COMPOSITE_TASK}
    out = []
    with h5py.File(cfg.states_path, "r") as ext, h5py.File(ROOT / "data/LIBERO-datasets/libero_goal" / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            if "split_frame" in g[d].attrs:
                f = int(g[d].attrs["split_frame"])
                out.append((raw["data"][d]["states"][f], f"{d}@split_frame={f} ({'val' if d in val_demos else 'train'})",
                            scene.demo_fixture_placement(raw["data"][d].attrs["model_file"])))
    return out


def rig():
    """→ (kit, 场景, 起点, 记录里的来源信息)。"""
    import torch

    from cerebel.envs.libero import LiberoGoalScene, instruction_specs
    from cerebel.evaluation.handoff import Kit
    from cerebel.policies.loading import load_policy, policy_action_spec, weights_digest
    from cerebel.provenance import collect, sha256_file
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sha = sha256_file(hd.CKPT)
    policy, a, cfg, ck = load_policy(hd.CKPT, dev)
    ema = weights_digest(policy.state_dict())
    if (sha, ema) != (hd.CKPT_SHA256, hd.CKPT_EMA):
        raise SystemExit(f"模型不是登记的那一个：{sha} {ema}")
    specs = instruction_specs()
    if tuple(specs[k]["text"] for k in hd.INDEX["D"]) != hd.CHAINS["D"]:
        raise SystemExit("D 链的指令与编号对不上")
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    kit = Kit(policy, cfg, vec.__getitem__, ck.get("name_embeddings"), {s["text"]: s["goal"] for s in specs}, load_json(REGIONS_PATH)["instructions"], policy_action_spec(a), dev)
    prov = collect()
    info = {"git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"], "ckpt": hd.CKPT, "ckpt_sha256": sha, "ema": ema, "control": "delta", "batch": "jam"}
    scene = LiberoGoalScene(specs[hd.INDEX["D"][0]]["task_id"], substeps=True)
    starts = demo_starts(cfg, a, scene)
    if len(starts) != hd.STARTS:
        raise SystemExit(f"D 链的起点有 {len(starts)} 个，应为 {hd.STARTS}")
    return kit, scene, starts, info


def episode(kit, scene, starts, info, t, probe=None):
    """按正式批的任务 t 跑一个回合 → npz 的内容（字典）。"""
    from cerebel.envs.libero.armlog import ArmRecorder
    from cerebel.evaluation.handoff import ChainLog, run_chain

    class JamLog(ChainLog):
        """小闭环的逐步记录，外加手臂的子步记录。start 在 reset 落稳之后调用，这时才挂上。"""

        def start(self, state):
            super().start(state)
            self.arm = ArmRecorder(scene.physics)
            self.arm.attach()
            if probe is not None:
                probe.attach(self.arm)

        def before_step(self, issued, cmd):
            if probe is not None:
                probe.step(issued)
            super().before_step(issued, cmd)

        def arrays(self, meta):
            if probe is not None:
                probe.detach()
            return {**super().arrays(meta), **self.arm.finish()}

    init, desc, fixtures = starts[t["start"]]
    log, t0 = JamLog(scene, kit.goals[hd.CHAINS["D"][0]]), time.time()
    r = run_chain(scene, kit, "D", "p10", t["seed"], init, fixtures, second=t["second"], seed2_offset=t["offset"], log=log)
    meta = dict(info, **r, **{k: t[k] for k in ("group", "episode", "start", "offset", "record")}, start_desc=desc, texts=list(hd.CHAINS["D"]), seconds=round(time.time() - t0, 2), tau=None)
    return log.arrays(meta)


def as_record(arrays):
    return {**arrays, "meta": json.loads(str(arrays["meta"]))}


# ======================================================================
# 核记录器
# ======================================================================
class Probe:
    """核对齐：每次 sim.step 之前把整份 mjData 复制一份，在副本上单独做一次 mj_forward；step 返回后，约束力、接触力、力矩应与副本逐位相同，
    记录器存下的也应与副本相同。只在交接之后的头几步做。另数一下 step 之前读到的力有多少个子步与这个子步的求解不同（说明为什么要在返回时读）。"""

    def __init__(self, steps):
        self.steps, self.k, self.on, self.subs, self.bad, self.stale, self.limit, self.touch, self.worst = steps, 0, False, 0, {}, 0, 0, 0, 0.0

    def attach(self, arm):
        import mujoco

        from cerebel.envs.libero.armlog import limit_rows, normal_forces
        self.sim, self.prev = arm.sim, arm.sim.step
        m, d = arm.m, arm.d

        def read(x):
            con = x.contact
            return {"efc_type": np.array(x.efc_type), "efc_id": np.array(x.efc_id), "efc_force": np.array(x.efc_force), "geom1": np.array(con.geom1), "geom2": np.array(con.geom2),
                    "接触法向力": normal_forces(m, x, range(x.ncon)), "qfrc_constraint": np.array(x.qfrc_constraint), "qfrc_actuator": np.array(x.qfrc_actuator)}

        def hooked(*a, **kw):
            if not self.on:
                return self.prev(*a, **kw)
            before, copy = read(d), mujoco.MjData(m)
            mujoco.mj_copyData(copy, m, d)
            mujoco.mj_forward(m, copy)
            out = self.prev(*a, **kw)
            want, got = read(copy), read(d)
            joint, side, force, dist = limit_rows(m, copy)
            hit = np.flatnonzero(arm.robot[np.stack([m.geom_bodyid[want["geom1"]], m.geom_bodyid[want["geom2"]]], 1)].any(1))
            L = arm.limit[-1] if arm.limit and arm.limit[-1][0][0] == arm.n - 1 else (None, *(np.zeros(0),) * 4)
            C = arm.contact[-1] if arm.contact and arm.contact[-1][0][0] == arm.n - 1 else (None, None, np.zeros(0))
            stored = {"记录的总约束力": (arm.rows["qfrc_constraint"][-1], want["qfrc_constraint"][arm.dof]), "记录的执行器力矩": (arm.rows["qfrc_actuator"][-1], want["qfrc_actuator"][arm.dof]),
                      "记录的限位关节": (L[1].astype(int), joint.astype(int)), "记录的限位反力": (L[3], force), "记录的接触法向力": (C[2], want["接触法向力"][hit])}
            for k, (x, y) in {**{k: (got[k], want[k]) for k in want}, **stored}.items():
                if x.shape != y.shape or x.tobytes() != y.tobytes():
                    self.bad[k] = self.bad.get(k, 0) + 1
                    self.worst = max(self.worst, float(np.abs(x - y).max()) if x.shape == y.shape and x.size else float("inf"))
            self.subs, self.limit, self.touch = self.subs + 1, self.limit + len(joint), self.touch + len(hit)
            self.stale += before["efc_force"].shape != got["efc_force"].shape or not np.array_equal(before["efc_force"], got["efc_force"])
            return out
        self.sim.step = hooked

    def step(self, issued):
        self.k += issued["segment"] == 1
        self.on = issued["segment"] == 1 and self.k <= self.steps

    def detach(self):
        self.sim.step = self.prev


def limit_on_model(scene):
    """真实模型：把一个关节手工设到限位外 / 里面，前向计算，看约束行。→ [(说明, 过不过, 读到的)]。"""
    from cerebel.envs.libero.armlog import ARM, ArmRecorder, limit_rows
    scene.reset(seed=0)
    ph = scene.physics
    arm, flat = ArmRecorder(ph), ph.flat_state()
    m = ph.mj_model

    def rows(i, q):
        f = flat.copy()
        f[1 + arm.qpos[i]] = q
        ph.set_flat_state(f)
        return [(arm.joints[j], "上限" if s > 0 else "下限", float(x)) for j, s, x, _ in zip(*limit_rows(m, ph.mj_data)) if arm.joints[j] in ARM]
    a, b = rows(3, -0.06), rows(3, -1.5)
    out = [("关节 4 设到 −0.06（越过上限）", [x[:2] for x in a] == [(ARM[3], "上限")] and a[0][2] > 0, a), ("关节 4 设到 −1.5（离得远）", b == [], b)]
    good, n = 0, 0
    for i in range(7):                                              # 7 个关节的两边各越过 0.01 弧度
        lo, hi = m.jnt_range[arm.joints.index(ARM[i])]
        for q, side in ((hi + 0.01, "上限"), (lo - 0.01, "下限")):
            n, good = n + 1, good + ([x[:2] for x in rows(i, q)] == [(ARM[i], side)])
    return out + [("7 个关节的上下限各越过 0.01 弧度，编号和方向都对", good == n, f"{good}/{n}")]


def limit_on_hinge():
    """单关节小模型：恒定力矩把它顶在限位上，静止后反力应等于力矩减去重力矩。→ 同上。"""
    import mujoco

    from cerebel.envs.libero.armlog import limit_rows
    out = []
    for torque, side in ((20.0, 1), (-20.0, -1), (0.0, 1)):          # 重力矩自己也能把它压在上限上
        m = mujoco.MjModel.from_xml_string(HINGE)
        d = mujoco.MjData(m)
        d.ctrl[0] = torque
        for _ in range(20000):
            mujoco.mj_step(m, d)
        joint, s, force, dist = limit_rows(m, d)
        want = side * (torque - float(d.qfrc_bias[0]))              # M·q̈ + bias = 力矩 + 约束力，静止时 约束力 = bias − 力矩；上限行的贡献是 −f
        ok = joint.tolist() == [0] and s.tolist() == [side] and abs(force[0] - want) < 1e-6 and abs(d.qvel[0]) < 1e-9
        out.append((f"单关节，力矩 {torque:g} 牛·米顶在{'上' if side > 0 else '下'}限", ok, f"反力 {force[0]:.9f}，应为 {want:.9f}（重力矩 {float(d.qfrc_bias[0]):.4f}），越过 {-dist[0]:.2e} 弧度"))
    return out


def recorder(out):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    todo = {t["episode"]: t for t in the_list()}
    items = limit_on_hinge()
    kit, scene, starts, info = rig()
    items += limit_on_model(scene)
    geom = js.elbow()
    for e in PROBE_EPISODES:
        p = Probe(PROBE_STEPS)
        rec = as_record(episode(kit, scene, starts, info, todo[e], p))
        items.append((f"对齐：D {e} 交接之后 {PROBE_STEPS} 步，副本上单独前向的约束力、接触力、力矩与 step 返回时读到的、记录器存下的逐位相同", not p.bad and p.subs == 25 * PROBE_STEPS,
                      f"{p.subs} 个子步（其中限位行 {p.limit} 条、机器人的接触点 {p.touch} 个），不同 {p.bad or 0}" + (f"，最大差 {p.worst:.3g}" if p.bad else "") + f"；step 之前读到的约束力与它不同的有 {p.stale} 个子步"))
        bad = js.self_check(rec, geom)
        items.append((f"D {e} 整条记录自洽（角度与速度、ctrl 与执行器力矩、限位行与角度、总约束力）", not bad, f"{len(rec['jam_q'])} 个子步，问题 {bad or 0}"))
        old = hs.load(FORMAL / f"D_p10_ep{e:03d}.npz")
        n, d = js.whole_diff(rec, old)
        x = js.cross_diff(rec, old)
        items.append((f"D {e} 挂着记录器和副本，轨迹与正式批逐位相同，新旧互核相同", not d and not x, f"{rec['meta']['steps']} 步、{n} 项，不同 {d + x or 0}"))
    scene.close()
    ok = all(bool(v) for _, v, _ in items)
    lines = ["# 核记录器", "", *hs.table(["项", "结果", "读到的"], [[a, "通过" if v else "**不通过**", x] for a, v, x in items])]
    out.mkdir(parents=True)
    (out / "recorder.json").write_text(json.dumps({"commit": git("rev-parse", "HEAD"), "passed": ok, "items": [[a, bool(v), str(x)] for a, v, x in items]}, ensure_ascii=False, indent=1))
    (out / "recorder.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


# ======================================================================
# 运行
# ======================================================================
def allowed():
    p = BASE / "recorder/recorder.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("记录器还没有核过，不能跑")


def run(n_jobs):
    allowed()
    need_clean()
    head, jobs = git("rev-parse", "HEAD"), the_list()
    plan = {"batch": "jam", "commit": head, "design_sha256": js.DESIGN_SHA256, "ckpt": hd.CKPT, "ckpt_sha256": hd.CKPT_SHA256, "tasks": jobs}
    p = BASE / "plan.json"
    if p.exists():
        if load_json(p) != plan:
            raise SystemExit(f"{p} 与这次的提交或清单不同：不能接着跑，也不覆盖")
    else:
        p.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    todo = sum(not (BASE / t["file"]).exists() for t in jobs)
    print(f"{len(jobs)} 个回合，还差 {todo} 个；提交 {head[:7]}", flush=True)
    t0, n_jobs, procs = time.time(), min(n_jobs, max(todo, 1)), []
    for i in range(n_jobs if todo else 0):
        with open(BASE / f"worker{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(n_jobs)], env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in procs]
    left = sum(not (BASE / t["file"]).exists() for t in jobs)
    with open(BASE / "queue.jsonl", "a") as f:
        f.write(json.dumps({"wall": round(time.time() - t0, 1), "jobs": n_jobs, "ran": todo - left, "left": left, "codes": codes, "commit": head}) + "\n")
    print(f"总计 {time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 个")
    return not left and not any(codes)


def worker(i, n):
    allowed()
    todo = [t for t in load_json(BASE / "plan.json")["tasks"][i::n] if not (BASE / t["file"]).exists()]
    if not todo:
        return
    kit, scene, starts, info = rig()
    for t in todo:
        t0, path = time.time(), BASE / t["file"]
        arrays = episode(kit, scene, starts, info, t)
        path.parent.mkdir(exist_ok=True)
        part = path.with_name(f"part{i}_{path.name}")
        np.savez_compressed(part, **arrays)
        if path.exists():
            raise SystemExit(f"{path} 已存在，不覆盖")
        os.replace(part, path)                                      # 写完才改名：有这个文件就是跑完了
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)      # 核对之前不看任何结果
    scene.close()


# ======================================================================
# 先核再读
# ======================================================================
def verify():
    out = BASE / "report"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    plan, jobs, geom = load_json(BASE / "plan.json"), the_list(), js.elbow()
    region = load_json(REGIONS_PATH)["instructions"][hd.CHAINS["D"][1]]
    miss = [t["file"] for t in jobs if not (BASE / t["file"]).exists()] + ([] if plan["tasks"] == jobs else ["plan.json 的清单与推出来的不同"])
    recs, whole, cross, own, n_items, steps = [], [], [], [], 0, 0
    for t in [] if miss else jobs:
        rec, old = hs.load(BASE / t["file"]), hs.load(FORMAL / Path(t["file"]).name)
        m = rec["meta"]
        if (m["git_commit"], m["git_dirty"], m["batch"]) != (plan["commit"], False, "jam"):
            miss.append(f"{t['file']} 不是从计划里那个提交跑的")
        k, d = js.whole_diff(rec, old)
        n_items, steps = n_items + k, steps + m["steps"]
        whole += [[t["episode"], d]] if d else []
        x = js.cross_diff(rec, old)
        cross += [[t["episode"], x]] if x else []
        s = js.self_check(rec, geom) + hs.self_check(rec, load_json(REGIONS_PATH)["instructions"])
        own += [[t["episode"], s]] if s else []
        recs.append(rec)
    items = [("1. 齐全", not miss and len(recs) == js.N_EPISODES and steps == js.N_STEPS, f"{len(recs)} 个记录、{steps} 步，问题 {len(miss)}"),
             ("1. 与正式批同一回合整条相同（全部数组、接触、meta）", not whole, f"{len(recs)} 回合、{steps} 步、{n_items} 项，不同 {len(whole)}"),
             ("2. 新旧互核：每步第 0 个子步的关节角、碗与手的逐子步接触", not cross, f"{len(recs)} 回合、{steps} 个关节角、{steps * js.SUB} 个子步，不同 {len(cross)}"),
             ("另加：手臂记录自洽", not own, f"{len(recs)} 回合、{steps * js.SUB} 个子步，不同 {len(own)}")]
    head = hs.table(["项", "结果", "说明"], [[a, "通过" if b else "**不通过**", c] for a, b, c in items])
    if not all(b for _, b, _ in items):
        print("\n".join(head))
        for k, v in (("齐全", miss), ("与正式批", whole), ("互核", cross), ("自洽", own)):
            for x in v:
                print(f"{k}：{x}")
        print("核对没有全过，不读结果，没有写任何报表")
        return False
    rows = [js.row_of(r, geom, region) for r in recs]
    lines = ["# 移位卡住的诊断", "", *head, *js.report(rows, geom)]
    out.mkdir()
    (out / "jam.json").write_text(json.dumps({"commit": plan["commit"], "checks": [[a, bool(b), c] for a, b, c in items], "geometry": geom, "rows": rows, "predictions": js.predictions(rows)}, ensure_ascii=False, indent=1))
    (out / "jam.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("recorder").add_argument("--out", default=str(BASE / "recorder"), help="写到哪个新目录（试跑时写到别处）")
    sub.add_parser("run").add_argument("--jobs", type=int, default=8)
    p = sub.add_parser("worker")
    p.add_argument("i", type=int)
    p.add_argument("n", type=int)
    sub.add_parser("verify")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "list":
        t = the_list()
        print(f"{len(t)} 个回合，与登记的清单相同：{[x['episode'] for x in t]}")
    elif a.cmd == "recorder":
        if a.out == str(BASE / "recorder"):
            need_clean()
        sys.exit(0 if recorder(a.out) else 1)
    elif a.cmd == "run":
        sys.exit(0 if run(a.jobs) else 1)
    elif a.cmd == "worker":
        worker(a.i, a.n)
    else:
        sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
