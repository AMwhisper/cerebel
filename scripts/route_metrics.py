"""路线统计（只读分析）：机械臂靠近目标抽屉时走的是哪条路线。链式评估和训练示教用完全相同的指标。

    python -u scripts/route_metrics.py --demos                       # 指令 #0"打开中层抽屉"的训练示教
    python -u scripts/route_metrics.py --chains a/results.json b/results.json ...   # run_chain.py 的结果
    python -u scripts/route_metrics.py --demos --chains ...          # 一起出交叉表
    python -u scripts/route_metrics.py --table runs/libero/names runs/libero/names_aug ...   # 多个模型的 C3 汇总表

两个指标：
  (a) 几何：末端第一次进入"柜面外侧 5 厘米"的那一步（从策略开始 / 示教片段开始算），记录
      Δz = 末端高度 − 目标抽屉把手横杆中心高度，
      偏航偏差 = |90° − ∠(把手横杆轴线, 夹爪开合方向)|（0° = 开合方向与横杆垂直，两指一前一后夹住横杆；
      90° = 开合方向与横杆平行，两指并排勾住横杆。哪一种是训练里的正常姿态，看示教的统计）。
      柜面：目标抽屉的拉开方向 n（关节轴 × 关节范围均值的符号，世界坐标）；柜面位置 = 柜子所有可碰撞 geom（不含把手）
      沿 n 的最外侧（box：中心 + Σ|R·n|·半长）；"柜面外侧 5 厘米范围内" = 末端沿 n 到柜面的距离 ≤ 5 厘米，
      且末端在柜子包围盒（各方向外扩 5 厘米）之内。夹爪开合方向 = 末端坐标系的 y 轴（两指连线与它的点积为 1.0）。
      路线：Δz ≥ 高处阈值 →"高处贴近"，否则"把手高度贴近"；从没进入 →"未接近"。
      高处阈值 = 目标把手与它正上方的把手之间高度差的一半（从模型算，中层抽屉为 3.5 厘米）。
  (b) 接触：从策略开始 / 示教片段开始，机械臂（含夹爪）第一次碰到柜子的步数。< EARLY 步 →"早接触"，否则"晚接触"；没碰到 →"未接触"。
示教：用 augment_fixtures.py 的办法逐帧 set_state（先恢复示教的设施摆放），复现每一帧的接触；末端位姿取提取文件里的 eef_pos / eef_quat。
链式评估：run_chain.py 在阶段 2 的策略开始时记下几何（route_geom），轨迹与接触是逐步记录的（traj、contacts）。
"""
import argparse
import collections
import json
import os

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

APPROACH_BAND = 0.05                                                # 柜面外侧 5 厘米
EARLY = 50                                                          # 早接触：策略开始后不到 50 步就碰到柜子
HANDLE_DEPTH = 0.025                                                # 抽屉刚体里距最外侧 geom 这么近以内的 geom 记为把手（米）
JAW_AXIS = 1                                                        # 夹爪开合方向 = 末端坐标系的 y 轴


# ---------------------------------------------------------------------- 接触（run_chain.py 也用）
def _chains(m):
    out = []
    for b in range(m.nbody):
        c = [b]
        while c[-1] != 0:
            c.append(int(m.body_parentid[c[-1]]))
        out.append(c)
    return out


def contact_tables(scene):
    """机械臂与设施接触检查用的表，从 MuJoCo 模型推出（仿真重建后刚体、geom 编号不变）。

    返回 (robot：机器人根刚体子树的刚体编号集合，fixture_of：设施刚体编号 → 设施名，label：设施 geom 编号 → 标签)。
    标签 "刚体名:geom 名"，把手加 "(把手)"：带滑动关节的设施刚体里，geom 中心沿拉开方向（关节轴 × 关节范围均值的符号，
    刚体坐标系）距最外侧 geom 不到 HANDLE_DEPTH 的那些（把手横杆与两根支柱；前面板在横杆后 2.7 厘米）。
    """
    e = scene.env.env
    m = e.sim.model
    chains = _chains(m)
    subtree = lambda b0: {b for b in range(m.nbody) if b0 in chains[b]}
    robot = subtree(m.body_name2id(e.robots[0].robot_model.root_body))
    fixture_of = {b: name for name, obj in e.fixtures_dict.items() for b in subtree(m.body_name2id(obj.root_body))}
    handle = set()
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        if int(m.jnt_type[j]) == 2 and b in fixture_of:            # 设施上的滑动关节（抽屉）
            handle |= set(handle_geoms(m, j))
    label = {g: f"{m.body_id2name(int(m.geom_bodyid[g]))}:{m.geom_id2name(g) or g}{'(把手)' if g in handle else ''}"
             for g in range(m.ngeom) if int(m.geom_bodyid[g]) in fixture_of}
    return robot, fixture_of, label


def collidable(m, g):
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def handle_geoms(m, j):
    """滑动关节 j 带动的刚体上的把手 geom，按沿拉开方向从外到内排序（第一个是横杆）。"""
    b = int(m.jnt_bodyid[j])
    open_dir = m.jnt_axis[j] * np.sign(m.jnt_range[j].mean())       # 拉开方向（刚体坐标系）
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and collidable(m, g)]
    proj = {g: float(open_dir @ m.geom_pos[g]) for g in gs}
    top = max(proj.values())
    return sorted((g for g in gs if proj[g] >= top - HANDLE_DEPTH), key=lambda g: -proj[g])


def touched_labels(scene, robot, fixture_of, label):
    """当前状态下机械臂碰到的设施 geom 标签集合。"""
    d, m = scene.env.env.sim.data, scene.env.env.sim.model
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 in robot and b2 in fixture_of:
            out.add(label[c.geom2])
        elif b2 in robot and b1 in fixture_of:
            out.add(label[c.geom1])
    return out


def part(label):
    """接触标签 → 部件（刚体名，把手另标）："wooden_cabinet_1_cabinet_top:wooden_cabinet_1_g18(把手)" → "…cabinet_top(把手)"。"""
    return label.split(":")[0] + ("(把手)" if label.endswith("(把手)") else "")


def first_contacts(contacts, fixture_of_label, since=None, actor=None):
    """逐步接触记录 → 每个设施第一次接触：{"step", "actor", "parts"（那一步接触的部件）, "steps"（从那一步起连续接触的步数）}。

    contacts：[[步, 阶段, 执行者, [标签...]], ...]（只有有接触的步）；since / actor：只看这一步之后 / 这个执行者的接触。
    """
    out = {}
    rows = [c for c in contacts if (since is None or c[0] > since) and (actor is None or c[2] == actor)]
    for fx in sorted({fixture_of_label(l) for c in rows for l in c[3]}):
        hit = [c for c in rows if any(fixture_of_label(l) == fx for l in c[3])]
        s0 = hit[0][0]
        steps = {c[0] for c in hit}
        n = 0
        while s0 + n in steps:
            n += 1
        out[fx] = {"step": s0, "actor": hit[0][2], "parts": sorted({part(l) for l in hit[0][3] if fixture_of_label(l) == fx}),
                   "steps": n}
    return out


# ---------------------------------------------------------------------- 几何
def target_drawer_joint(m, goal):
    """指令完成谓词里的区域 → 它运动链上的滑动关节（目标抽屉）。没有就返回 None。"""
    chains = _chains(m)
    for pred in goal:
        for arg in pred[1:]:
            try:
                b = int(m.site_bodyid[m.site_name2id(arg)])
            except Exception:                                       # 不是标记点
                continue
            for bb in chains[b]:
                for j in range(m.body_jntadr[bb], m.body_jntadr[bb] + m.body_jntnum[bb]):
                    if int(m.jnt_type[j]) == 2:
                        return m.joint_id2name(j)
    return None


def route_geometry(scene, joint):
    """当前状态下，目标抽屉 joint 所在设施的几何（世界坐标）：拉开方向 n、柜面位置、包围盒、把手横杆中心与轴线、高处阈值。"""
    e = scene.env.env
    m, d = e.sim.model, e.sim.data
    j = m.joint_name2id(joint)
    b = int(m.jnt_bodyid[j])
    _, fixture_of, _ = contact_tables(scene)
    fx = fixture_of[b]
    n = d.xmat[b].reshape(3, 3) @ (m.jnt_axis[j] * np.sign(m.jnt_range[j].mean()))
    handles = {jj: handle_geoms(m, jj) for jj in range(m.njnt)
               if int(m.jnt_type[jj]) == 2 and fixture_of.get(int(m.jnt_bodyid[jj])) == fx}
    all_handle = {g for gs in handles.values() for g in gs}
    bar = handles[j][0]
    R_bar = d.geom_xmat[bar].reshape(3, 3)
    axis = R_bar[:, int(np.argmax(m.geom_size[bar]))]               # 横杆最长的那根轴
    face, lo, hi = -np.inf, np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if fixture_of.get(int(m.geom_bodyid[g])) != fx or not collidable(m, g):
            continue
        c, R = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        ext = np.abs(R) @ m.geom_size[g] if int(m.geom_type[g]) == 6 else np.full(3, m.geom_rbound[g])   # box 的世界包围盒半长
        lo, hi = np.minimum(lo, c - ext), np.maximum(hi, c + ext)
        if g not in all_handle:
            face = max(face, float(n @ c + np.abs(n) @ ext))
    hz = float(d.geom_xpos[bar][2])
    above = [float(d.geom_xpos[gs[0]][2]) - hz for jj, gs in handles.items() if jj != j and d.geom_xpos[gs[0]][2] > hz]
    return {"joint": joint, "fixture": fx, "n": n.tolist(), "face": face, "lo": lo.tolist(), "hi": hi.tolist(),
            "handle": d.geom_xpos[bar].tolist(), "handle_axis": axis.tolist(),
            "high_threshold": min(above) / 2 if above else 0.035}


def approach(pos, quat, geom):
    """逐步末端位姿 → 第一次进入柜面外侧 APPROACH_BAND 的下标与那一刻的 Δz、偏航偏差（度）；没进入返回 None。"""
    n, lo, hi = np.array(geom["n"]), np.array(geom["lo"]) - APPROACH_BAND, np.array(geom["hi"]) + APPROACH_BAND
    for i, p in enumerate(pos):
        if n @ p - geom["face"] <= APPROACH_BAND and np.all(p >= lo) and np.all(p <= hi):
            jaw = Rotation.from_quat(quat[i]).as_matrix()[:, JAW_AXIS]
            ang = np.degrees(np.arccos(np.clip(abs(jaw @ np.array(geom["handle_axis"])), 0, 1)))
            return {"index": i, "dz": float(p[2] - geom["handle"][2]), "yaw_dev": float(abs(90 - ang))}
    return None


def route_labels(app, first_contact, geom):
    """（几何路线，接触路线）。"""
    geo = "未接近" if app is None else ("高处贴近" if app["dz"] >= geom["high_threshold"] else "把手高度贴近")
    con = "未接触" if first_contact is None else ("早接触" if first_contact < EARLY else "晚接触")
    return geo, con


# ---------------------------------------------------------------------- 示教与链式评估
def analyze_demos(instruction="open the middle drawer of the cabinet"):
    """训练示教里这条指令的片段：逐帧 set_state 复现接触；几何取片段第一帧。返回每段一条记录。"""
    from cerebel.config import ROOT, Config
    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.envs.libero_goal import LiberoGoalScene, instruction_specs, task_id_by_name
    cfg = Config()
    segs, instr, _ = load_segments(cfg)
    train, _ = split_by_demo(segs, 2, 42)
    k = instr.index(instruction)
    goal = {s["text"]: s["goal"] for s in instruction_specs()}[instruction]
    out = []
    by_task = collections.defaultdict(list)
    for s in train:
        if s["instr"] == k:
            by_task[s["task"]].append(s)
    for task, ss in by_task.items():
        scene = LiberoGoalScene(task_id_by_name(task))
        robot, fixture_of, label = contact_tables(scene)
        m = scene.env.env.sim.model
        label_fixture = {l: fixture_of[int(m.geom_bodyid[g])] for g, l in label.items()}
        joint = target_drawer_joint(m, goal)
        with h5py.File(ROOT / f"data/LIBERO-datasets/libero_goal/{task}_demo.hdf5", "r") as raw, \
                h5py.File(cfg.states_path, "r") as ext:
            for s in ss:
                d = raw["data"][s["demo"]]
                scene.use_demo_fixtures(d.attrs["model_file"])
                states = d["states"][()]
                a, n = s["start"], len(s["action"])
                scene.set_state(states[a])
                geom = route_geometry(scene, joint)
                first = None
                for t in range(n):                                  # 第 t 帧 = 执行了 t 个动作之后的状态
                    scene.set_state(states[a + t])
                    if any(label_fixture[l] == geom["fixture"] for l in touched_labels(scene, robot, fixture_of, label)):
                        first = t
                        break
                pos, quat = ext[task][s["demo"]]["eef_pos"][a:a + n], ext[task][s["demo"]]["eef_quat"][a:a + n]
                app = approach(pos, quat, geom)
                out.append({"demo": f"{task}/{s['demo']}", "first_contact": first, "approach": app, "geom": geom,
                            "routes": route_labels(app, first, geom)})
        scene.close()
    return out


def analyze_chain(path):
    """run_chain.py 的结果：进入阶段 2、记录了 route_geom 的回合。

    步数与示教一致按"策略已执行的动作数"计：轨迹从策略开始那一刻的状态（移位的最后一步）算起，
    第一次接触 = 接触那一步 − 策略开始那一步。
    """
    R = json.load(open(path))
    out = []
    for e in R["episodes"]:
        if not e["stages"][1]["reached"] or e.get("policy2_start") is None or not e.get("route_geom"):
            continue
        p0 = e["policy2_start"]
        rows = [r for r in e["traj"] if r[0] == p0 or (r[0] > p0 and r[2] == "p")]
        pos, quat = np.array([r[3:6] for r in rows]), np.array([r[6:10] for r in rows])
        fc = e["first_contact_stage2_policy"].get(e["route_geom"]["fixture"])
        first = None if fc is None else fc["step"] - p0
        app = approach(pos, quat, e["route_geom"]) if len(rows) else None
        out.append({"episode": e["episode"], "bottle": e["first_goal_after_reposition"], "success": e["stages"][1]["done"],
                    "first_contact": first, "approach": app, "routes": route_labels(app, first, e["route_geom"])})
    return out


TABLE_SETTINGS = [                                                  # --table：每种设置按顺序找第一个存在的结果目录
    ("hold 1", ["chain_C3_ep0100_n50_s0_report_repo_route", "chain_C3_ep0100_n50_s0_report_repo"]),
    ("hold 10", ["chain_C3_ep0100_n50_s0_report_repo_hold10_route", "chain_C3_ep0100_n50_s0_report_repo_hold10"]),
    ("hold 1 + 物体诊断", ["chain_C3_ep0100_n50_s0_report_repo_resetobjs"]),
    ("hold 10 + 物体诊断", ["chain_C3_ep0100_n50_s0_report_repo_hold10_resetobjs"]),
    ("hold 1 + 物体诊断（只换位置）", ["chain_C3_ep0100_n50_s0_report_repo_resetobjs_pos"]),
    ("hold 1 + 物体诊断（只换朝向）", ["chain_C3_ep0100_n50_s0_report_repo_resetobjs_rot"]),
]


def table(model_dirs):
    """多个模型的 C3 汇总：每种设置下，"移位后酒瓶还在架上 / 已经掉下"两种情况的阶段 2 成功率与早接触比例。

    有逐步记录（contacts、route_geom）的结果优先；只有旧结果时早接触记为"—"。早接触 = 阶段 2 策略开始后不到 EARLY 步碰到柜子。
    """
    print(f"| 模型 | 设置 | 结果目录 | 酒瓶在架上：阶段 2 成功 | 早接触 | 已掉下：阶段 2 成功 | 早接触 |")
    print("|---|---|---|---|---|---|---|")
    for md in model_dirs:
        for name, cands in TABLE_SETTINGS:
            found = [f"{md}/{c}" for c in cands if os.path.exists(f"{md}/{c}/results.json")]
            if not found:
                print(f"| {os.path.basename(md)} | {name} | （没有） | | | | |")
                continue
            loaded = [(f, json.load(open(f"{f}/results.json"))) for f in found]
            f, R = next(((f, R) for f, R in loaded if all("route_geom" in e for e in R["episodes"])), loaded[0])
            s2 = [e for e in R["episodes"] if e["stages"][1]["reached"]]
            cells = []
            for bottle in (True, False):
                g = [e for e in s2 if e["first_goal_after_reposition"] is bottle]
                ok = sum(e["stages"][1]["done"] for e in g)
                if all(e.get("route_geom") for e in g):
                    early = sum(e["first_contact_stage2_policy"].get(e["route_geom"]["fixture"], {}).get("step", 10 ** 9)
                                - e["policy2_start"] < EARLY for e in g)
                    cells += [f"{ok}/{len(g)}", f"{early}/{len(g)}"]
                else:
                    cells += [f"{ok}/{len(g)}", "—"]
            print(f"| {os.path.basename(md)} | {name} | `{os.path.basename(f)}` | " + " | ".join(cells) + " |")


def summarize(name, recs):
    """打印：两种路线标签的比例、交叉表、Δz / 偏航偏差 / 第一次接触的分布。"""
    print(f"\n== {name}：{len(recs)} 段")
    geo = collections.Counter(r["routes"][0] for r in recs)
    con = collections.Counter(r["routes"][1] for r in recs)
    print("  几何路线 " + "，".join(f"{k} {v}" for k, v in geo.most_common()) + "；接触路线 " + "，".join(f"{k} {v}" for k, v in con.most_common()))
    cross = collections.Counter(r["routes"] for r in recs)
    print("  交叉表（几何 × 接触）：" + "，".join(f"{g}×{c} {v}" for (g, c), v in sorted(cross.items())))
    dz = [r["approach"]["dz"] * 100 for r in recs if r["approach"]]
    yaw = [r["approach"]["yaw_dev"] for r in recs if r["approach"]]
    idx = [r["approach"]["index"] for r in recs if r["approach"]]
    fc = [r["first_contact"] for r in recs if r["first_contact"] is not None]
    if dz:
        print(f"  进入柜面 5 厘米：第 {np.median(idx):.0f} 步（中位数，{min(idx)}~{max(idx)}）；Δz {np.median(dz):+.1f} 厘米"
              f"（{min(dz):+.1f}~{max(dz):+.1f}）；偏航偏差 {np.median(yaw):.0f}°（{min(yaw):.0f}~{max(yaw):.0f}）")
    if fc:
        print(f"  第一次碰柜子：第 {np.median(fc):.0f} 步（中位数，{min(fc)}~{max(fc)}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", action="store_true")
    ap.add_argument("--chains", nargs="*", default=[])
    ap.add_argument("--table", nargs="*", default=[])               # 模型目录（含 ep0100.pt 与 chain_C3_* 结果）
    ap.add_argument("--out", default=None)                          # 把逐段 / 逐回合的记录存成 json
    args = ap.parse_args()
    if args.table:
        table(args.table)
    dump = {}
    if args.demos:
        recs = analyze_demos()
        summarize("训练示教 #0 打开中层抽屉", recs)
        dump["demos"] = recs
    for path in args.chains:
        recs = analyze_chain(path)
        dump[path] = recs
        summarize(path, recs)
        for bottle in (True, False):
            for ok in (True, False):
                g = [r for r in recs if r["bottle"] is bottle and r["success"] is ok]
                if g:
                    summarize(f"  {path.split('/')[-2]}：移位后第一条指令{'仍成立' if bottle else '已不成立'}、阶段 2 {'成功' if ok else '失败'}", g)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dump, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
