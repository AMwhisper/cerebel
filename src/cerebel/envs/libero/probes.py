"""评估方的只读工具（LIBERO / MuJoCo 专用）：机械臂与设施的接触、抽屉把手、目标抽屉、路线几何、抓取判断。

由 scripts/route_metrics.py、scripts/run_chain.py 移来（2026-12 结构重构）；只读仿真，不影响行为。
中间层和上层看不到这些记录。定义（把手、标签等）见 contact_tables 与 route_geometry 的说明。
"""
import numpy as np

HANDLE_DEPTH = 0.025                                                # 抽屉刚体里距最外侧 geom 这么近以内的 geom 记为把手（米）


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
    ph = scene.physics
    m = ph.model
    chains = _chains(m)
    subtree = lambda b0: {b for b in range(m.nbody) if b0 in chains[b]}
    robot = subtree(m.body_name2id(ph.robot_root_body()))
    fixture_of = {b: name for name, root in ph.fixture_roots().items() for b in subtree(m.body_name2id(root))}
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
    d, m = scene.physics.data, scene.physics.model
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 in robot and b2 in fixture_of:
            out.add(label[c.geom2])
        elif b2 in robot and b1 in fixture_of:
            out.add(label[c.geom1])
    return out


def target_drawer_joint(scene, goal):
    """指令完成谓词里的区域 → 它运动链上的滑动关节（目标抽屉）。没有就返回 None。"""
    m = scene.physics.model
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
    m, d = scene.physics.model, scene.physics.data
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


def label_fixtures(scene, fixture_of, label):
    """接触标签 → 设施名（contact_tables 的两张表合起来）。"""
    m = scene.physics.model
    return {l: fixture_of[int(m.geom_bodyid[g])] for g, l in label.items()}


def grasped(scene, object_name):
    """夹爪两侧指垫是否都接触到这个物体（robosuite 的 _check_grasp）。"""
    return scene.physics.grasped(object_name)
