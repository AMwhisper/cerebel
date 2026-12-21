"""示教生成 v2 · 闭环重放与筛选（P2、P4；需要 LIBERO）。设计见 CLAUDE.md"示教生成 v2"。

重放（Replayer）：
  1. 设置源示教第 0 帧的扁平状态，按 model_file 恢复设施（scene.reset(..., settle=0)：不落稳）；
  2. 平移被操作物体（z、朝向不变）；挪动有效性同 choose_displacement：挪动后只与桌面接触 → 保持 SETTLE 步落稳
     （scene.hold，P0 修好的按控制模式保持）→ 仍只与桌面接触、高度变化 < Z_TOL、指令谓词为假；
  3. 执行 T 步（绝对模式：命令见 demogen.labels）；子步接触记录器全程开着。
  保存 s_0…s_T（扁平状态，T+1 个）和 T 个命令；每步之后读回控制器的目标（goal_pos、goal_ori，世界系 grip site）。
记录器里每个策略步的第 0 个子步就是这一步开始时的状态 s_t（robosuite 刚 forward，控制器 set_goal 读的也是它），
  所以逐步的末端（TCP = grip site）与物体位姿、增量标签的 (p_c, R_c) 都取第 0 个子步。

接触类别（envs/libero/substeps.py）：arm、palm、finger_l、finger_r（机器人；夹爪 = palm + 两指），物体名、设施名、table、world（环境）。
手指穿透：手指（finger_l / finger_r）与物体、设施、桌面、world 的接触里最大的穿透深度。机器人自身之间的接触不算。
接触规则（只在窗口里检查，窗口外的抓取、放置接触都允许；obj = 被操作物体，support = 重放第 0 步时与它接触的非机器人类别）：
  窗口 1：机器人与任何非机器人的接触都违规；obj 与 support 以外的接触违规。
  窗口 2：只允许夹爪（palm、两指）↔ obj；arm ↔ obj、机器人 ↔ 其他任何非机器人、obj ↔ 夹爪以外的任何东西都违规。
抓取稳定性（W2 = [t_lift, t_lift + L)，逐步取第 0 个子步）：
  p_eo(t) = R_e(t)ᵀ[p_o(t) − p_e(t)]，R_eo(t) = R_e(t)ᵀR_o(t)；
  D_p = max ‖p_eo(t) − p_eo(t_lift)‖，D_R = max arccos(clip((tr[R_eo(t_lift)ᵀR_eo(t)] − 1)/2, −1, 1))。
"""
import numpy as np

from cerebel.actions import quat_to_mat
from cerebel.envs.libero.specs import OBJECTS

SETTLE = 10                 # 挪动之后保持落稳的步数（与 choose_displacement 相同）
Z_TOL = 0.01                # 落稳前后被挪物体的高度变化上限（米）
UNMOVED_TOL = 0.01          # 非目标物体全程位移上限（米）
ROBOT = ("arm", "palm", "finger_l", "finger_r")
GRIPPER = ("palm", "finger_l", "finger_r")
FINGERS = ("finger_l", "finger_r")


GRIPPER_OPEN = (1.0, -1.0)   # 夹爪 current_action 的张开饱和值（P2.6 里所有来源首次闭合前的取值）


class Replayer:
    """一个任务场景上的重放器（control：absolute / delta）。
    sim_opts（默认 None = 当前 MuJoCo 的默认设置）：仿真设置的候选，每次 reset 之后重新设上（hard reset 会重建模型）。
      {"nativeccd": False}：关闭 MuJoCo 的原生凸体碰撞检测（mjDSBL_NATIVECCD；3.x 才有这个标志）。"""

    def __init__(self, task_id, control="absolute", sim_opts=None):
        from cerebel.envs.libero import LiberoGoalScene
        self.control = control
        self.sim_opts = dict(sim_opts or {})
        self.scene = LiberoGoalScene(task_id, control=control, substeps=True)

    def apply_sim_opts(self):
        """把 sim_opts 设到当前模型上（reset 之后调用），然后 forward（不改变状态）。"""
        if not self.sim_opts:
            return
        import mujoco
        m = self.scene.physics.mj_model
        if "nativeccd" in self.sim_opts:
            bit = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            m.opt.disableflags = (m.opt.disableflags | bit) if not self.sim_opts["nativeccd"] else (m.opt.disableflags & ~bit)
        self.scene.physics.forward()

    def flat(self):
        return np.array(self.scene.physics.sim.get_state().flatten())

    def poses(self):
        """此刻的实际位姿（sim.data 里的 grip site，不 forward）与控制器的目标位姿（goal_pos / goal_ori；还没设过时为 None）。"""
        ph = self.scene.physics
        ctrl, m, d = ph.arm_controller(), ph.model, ph.data
        i = m.site_name2id(ctrl.eef_name)
        g = lambda x: None if x is None else np.array(x, dtype=np.float64).tolist()
        return {"actual_pos": np.array(d.site_xpos[i]).tolist(), "actual_R": np.array(d.site_xmat[i]).reshape(3, 3).tolist(),
                "goal_pos": g(getattr(ctrl, "goal_pos", None)), "goal_R": g(getattr(ctrl, "goal_ori", None))}

    def sync(self):
        """完全同步（只在生成路径里用，默认不做）：controller.update(force=True) 读当前实际位姿，reset_goal() 把位置、朝向目标
        都设成它（robosuite 的 OSC）。不做时，reset 之后控制器缓存的还是重建时的位姿，第一个保持步会被拉向那里（见"EefTarget 第 1 步"）。"""
        ctrl = self.scene.physics.arm_controller()
        ctrl.update(force=True)
        ctrl.reset_goal()
        self.scene.substeps.mark("after_sync")

    def set_gripper(self, value):
        """设置夹爪的内部累积量 current_action（robosuite PandaGripper：每个子步按命令的符号 ±0.01 积分，限幅 ±1）。"""
        self.scene.env.env.robots[0].gripper.current_action = np.array(value, dtype=np.float64)
        self.scene.substeps.mark("after_gripper_init")

    def setup(self, flat0, fixtures, obj, offset_xy, goal, seed=0, settle=SETTLE, sync=False, gripper_open=False):
        """第 1、2 步 → {"valid", "why", "d_A"（落稳后的实测水平偏移）, "dz", "p0"（挪动前的物体位置）, "flat0"（s_0）,
        "contacts0"（挪动前与物体接触的刚体）}。偏移为 0（P2 的零偏移重放）时不平移，也不做挪动有效性检查（只落稳）：
        有的源示教第 0 帧物体本来就碰着别的东西（如 #1 demo_6 的碗碰着盘子），这不是挪动造成的。
        sync = True：平移之后、保持之前做完全同步（见 sync）。返回值另有 "poses"：同步前、同步后、保持结束后的实际与目标位姿。
        gripper_open = True（P2.6 第二轮的 G）：同步之后把夹爪的 current_action 设成张开饱和值 GRIPPER_OPEN（环境重建后它是 0）。"""
        sc, ph = self.scene, self.scene.physics
        st = sc.reset(flat0, seed=seed, fixtures=fixtures, settle=0)
        self.apply_sim_opts()
        i = OBJECTS.index(obj)
        p0 = np.array(st["obj_pos"][i], dtype=np.float64)
        contacts0 = sorted(ph.contacts_of(obj))
        off = np.array([offset_xy[0], offset_xy[1], 0.0])
        poses = {}
        if not np.any(off):
            poses["before_sync"] = self.poses()
            if sync:
                self.sync()
            if gripper_open:
                self.set_gripper(GRIPPER_OPEN)
            poses["after_sync"] = self.poses()
            st = sc.hold(settle)
            poses["after_hold"] = self.poses()
            p1 = np.array(st["obj_pos"][i], dtype=np.float64)
            return {"valid": True, "why": None, "d_A": (p1 - p0)[:2], "dz": float(p1[2] - p0[2]), "p0": p0,
                    "flat0": self.flat(), "contacts0": contacts0, "poses": poses}
        ph.translate_object(obj, off)
        c = ph.contacts_of(obj)
        if c != {"table"}:
            return {"valid": False, "why": "moved:" + (",".join(sorted(c)) or "no_contact"), "d_A": None, "dz": None, "p0": p0,
                    "contacts0": contacts0}
        poses["before_sync"] = self.poses()
        if sync:
            self.sync()
        if gripper_open:
            self.set_gripper(GRIPPER_OPEN)
        poses["after_sync"] = self.poses()
        st = sc.hold(settle)
        poses["after_hold"] = self.poses()
        c = ph.contacts_of(obj)
        p1 = np.array(st["obj_pos"][i], dtype=np.float64)
        dz = float(p1[2] - p0[2])
        why = None
        if c != {"table"}:
            why = "settled:" + (",".join(sorted(c)) or "no_contact")
        elif abs(dz) >= Z_TOL:
            why = f"dz={dz:.4f}"
        elif sc.check(goal):
            why = "goal_true"
        return {"valid": why is None, "why": why, "d_A": (p1 - p0)[:2], "dz": dz, "p0": p0, "flat0": self.flat(),
                "contacts0": contacts0, "poses": poses}

    def setup_mid(self, flat, fixtures, gripper, seed=0):
        """P2.6-C：从示教中间的状态 s_t 出发（不落稳、不做 reset_goal：绝对模式每步的 set_goal 会覆盖目标）。
        reset 到 s_t（按 model_file 恢复设施，设扁平状态并 forward）→ 控制器 update(force=True)（读当前位姿）→
        夹爪 current_action = gripper（由命令历史积分，见 onestep.gripper_accumulate）→ qacc_warmstart 明确设为 0
        （hard reset 重建仿真后本来就是 0）。→ {"flat0", "poses"}。"""
        sc, ph = self.scene, self.scene.physics
        sc.reset(flat, seed=seed, fixtures=fixtures, settle=0)
        self.apply_sim_opts()
        ph.arm_controller().update(force=True)
        self.set_gripper(gripper)
        ph.mj_data.qacc_warmstart[:] = 0.0
        sc.substeps.mark("after_mid_init")
        return {"flat0": self.flat(), "poses": self.poses()}

    def full_snapshot(self):
        """P2.6-C 热启动对照的完整快照（只读；在两个策略步之间取，即某一步执行之前）：扁平状态、qacc_warmstart、ctrl、
        OSC 控制器对象上的全部数值属性（numpy 数组、数、布尔：目标、缓存的位姿 / 速度 / 雅可比 / 质量矩阵、new_update 等）、
        夹爪的 current_action。ctrl 在每个子步 mj_step 之前都会被覆盖，存它只为完整。"""
        import copy
        ph = self.scene.physics
        d = ph.mj_data
        num = (np.ndarray, np.generic, bool, int, float)
        cs = {k: copy.deepcopy(v) for k, v in vars(ph.arm_controller()).items() if isinstance(v, num)}
        return {"flat": self.flat(), "qacc_warmstart": np.array(d.qacc_warmstart), "ctrl": np.array(d.ctrl), "controller": cs,
                "gripper": np.array(self.scene.env.env.robots[0].gripper.current_action, dtype=np.float64)}

    def restore_snapshot(self, snap, warmstart=True):
        """把 full_snapshot 的快照设回当前环境（同一条来源、同样的设施摆放，先用 setup 重建过）：扁平状态 + forward →
        qacc_warmstart（warmstart = False 时设为 0，其余都相同）、ctrl → 控制器的数值属性 → 夹爪的 current_action。"""
        import copy
        ph = self.scene.physics
        ph.set_flat_state(snap["flat"])
        d = ph.mj_data
        d.qacc_warmstart[:] = snap["qacc_warmstart"] if warmstart else 0.0
        d.ctrl[:] = snap["ctrl"]
        ctrl = ph.arm_controller()
        for k, v in snap["controller"].items():
            setattr(ctrl, k, copy.deepcopy(v))
        self.scene.env.env.robots[0].gripper.current_action = np.array(snap["gripper"], dtype=np.float64)
        self.scene.substeps.mark("after_restore")

    def run(self, cmds, t_close=None, snap_at=()):
        """第 3 步：逐步执行命令 → {"flats" [T+1, 79], "goal_pos" [T, 3], "goal_ori" [T, 3, 3], "rec"（记录器数组）,
        "step0"（第一个重放步在记录器里的步号）}。t_close：第一次闭合命令的步号，记录器开着 probe 时在执行它之前记一个快照。
        snap_at（默认空）：在这些步执行之前取完整快照（full_snapshot，只读），返回值另有 "snaps" {步: 快照}。"""
        sc, ph = self.scene, self.scene.physics
        step0 = sc.substeps.step_index + 1
        flats, gp, go, snaps = [self.flat()], [], [], {}
        for t, c in enumerate(cmds):
            if t == t_close:
                sc.substeps.mark("before_first_close")
            if t in snap_at:
                snaps[t] = self.full_snapshot()
            sc.step(c)
            ctrl = ph.arm_controller()
            gp.append(np.array(ctrl.goal_pos, dtype=np.float64))
            go.append(np.array(ctrl.goal_ori, dtype=np.float64))
            flats.append(self.flat())
        out = {"flats": np.array(flats), "goal_pos": np.array(gp), "goal_ori": np.array(go),
               "rec": sc.substeps.arrays(), "step0": step0}
        if snap_at:
            out["snaps"] = snaps
        return out

    def run_adaptive(self, T, choose, after=None, t_close=None):
        """P4b：逐步决定命令的重放（run 的默认路径不变）。choose(t) 在第 t 步执行之前调用、返回这一步的命令（可以读当前状态，
        如 controller_pose）；after(t, goal_pos, goal_ori)（可选）在执行之后调用。返回值与 run 相同。"""
        sc, ph = self.scene, self.scene.physics
        step0 = sc.substeps.step_index + 1
        flats, gp, go = [self.flat()], [], []
        for t in range(T):
            c = choose(t)
            if t == t_close:
                sc.substeps.mark("before_first_close")
            sc.step(c)
            ctrl = ph.arm_controller()
            gp.append(np.array(ctrl.goal_pos, dtype=np.float64))
            go.append(np.array(ctrl.goal_ori, dtype=np.float64))
            if after is not None:
                after(t, gp[-1], go[-1])
            flats.append(self.flat())
        return {"flats": np.array(flats), "goal_pos": np.array(gp), "goal_ori": np.array(go), "rec": sc.substeps.arrays(), "step0": step0}

    def controller_pose(self):
        """控制器下一次 set_goal 会读到的 grip site 位姿（先 sim.forward()，不改状态；与记录器第 0 个子步的 tcp_pos / tcp_mat 同一个量）。"""
        return self.scene.physics.controller_eef_pose()

    def check(self, goal):
        return self.scene.check(goal)

    def watch(self, obj):
        """打开记录器的 detail、probe（对 obj），并给快照加上夹爪的 current_action、OSC 的 initial_joint 与目标朝向。下一次 reset 起生效。"""
        rec = self.scene.substeps
        rec.detail = rec.probe = obj

        def extra():
            rob = self.scene.env.env.robots[0]
            c = rob.controller
            g = lambda x: None if x is None else np.array(x, dtype=np.float64).tolist()
            return {"gripper_current_action": g(getattr(rob.gripper, "current_action", None)),
                    "osc_initial_joint": g(getattr(c, "initial_joint", None)), "osc_goal_ori": g(getattr(c, "goal_ori", None))}
        rec.extra = extra

    def close(self):
        self.scene.close()


# ======================================================================
# 记录的整理（只用 numpy）
# ======================================================================
def step_rows(rec, step0, T):
    """重放第 t 步第 0 个子步在记录里的行号 [T]，以及每个子步行属于第几个重放步（不属于重放的为 −1）。"""
    meta = rec["meta"]
    step = np.where(meta[:, 0] >= step0, meta[:, 0] - step0, -1)
    rows = np.where((meta[:, 1] == 0) & (step >= 0))[0]
    assert len(rows) == T, (len(rows), T)
    return rows, step


def class_ids(rec, names):
    return [rec["classes"].index(n) for n in names if n in rec["classes"]]


SUBSTEPS = 25           # 每个策略步的仿真子步数（20 Hz 控制、500 Hz 仿真）


def replay_contact_rows(rec, step0, T, robot=ROBOT):
    """正式重放（重放步 0…T − 1，不含落稳段）里"两端恰有一端属于机器人集合、另一端是任何非机器人刚体"的接触行
    → (接触行下标 [K]（按时间升序）, 重放步号 [K], 子步号 [K])。机器人自碰、环境与环境之间的接触不算。
    校验（不符就 ValueError）：记录里有 meta、contact_sub、contact_class、classes；正式重放的策略步恰好是 0…T − 1，
    每一步的子步恰好是 0…SUBSTEPS − 1（按记录顺序）；接触行指向存在的子步。"""
    for key in ("meta", "contact_sub", "contact_class", "classes"):
        if key not in rec:
            raise ValueError(f"接触记录缺失：没有 {key}")
    meta, sub, cc = np.asarray(rec["meta"]), np.asarray(rec["contact_sub"]), np.asarray(rec["contact_class"])
    if meta.ndim != 2 or meta.shape[1] < 2 or len(sub) != len(cc) or (len(cc) and (cc.ndim != 2 or cc.shape[1] != 2)):
        raise ValueError("接触记录的形状不对")
    if len(sub) and (sub.min() < 0 or sub.max() >= len(meta)):
        raise ValueError("接触行指向不存在的子步")
    st = meta[:, 0] - step0
    rows = np.where(st >= 0)[0]
    exp_step = np.repeat(np.arange(T), SUBSTEPS)
    exp_sub = np.tile(np.arange(SUBSTEPS), T)
    if len(rows) != T * SUBSTEPS or not (np.array_equal(st[rows], exp_step) and np.array_equal(meta[rows, 1], exp_sub)):
        raise ValueError(f"正式重放的步号对不齐（期望 {T} 步 × {SUBSTEPS} 个子步，从 step0 = {step0} 起）")
    rob = np.isin(cc, class_ids(rec, robot)) if len(cc) else np.zeros((0, 2), bool)
    ext = (rob[:, 0] ^ rob[:, 1]) & (st[sub] >= 0) if len(cc) else np.zeros(0, bool)
    j = np.where(ext)[0]
    j = j[np.argsort(sub[j], kind="stable")]
    return j, st[sub[j]].astype(int), meta[sub[j], 1].astype(int)


def contact_boundary(rec, step0, T, robot=ROBOT):
    """接触边界 k（G1 续跑离桌前分叉的审阅）：正式重放里第一个机器人–外界接触所在的策略步（零基，相对 step0）；没有时为 math.inf。
    TCP[t] 是第 t 步执行前的值，所以 t ≤ k 的 TCP[t] 还在第一次接触之前。校验见 replay_contact_rows。"""
    import math
    _, steps, _ = replay_contact_rows(rec, step0, T, robot)
    return int(steps[0]) if len(steps) else math.inf


def first_robot_contact(rec, step0, T, robot=ROBOT):
    """第一个机器人–外界接触 → {"step", "substep", "robot", "other", "bodies", "depth"}；没有时为 None。"""
    j, steps, subs = replay_contact_rows(rec, step0, T, robot)
    if not len(j):
        return None
    names, rid = rec["classes"], set(class_ids(rec, robot))
    a, b = (int(x) for x in rec["contact_class"][j[0]])
    r_, o_ = (a, b) if a in rid else (b, a)
    out = {"step": int(steps[0]), "substep": int(subs[0]), "robot": names[r_], "other": names[o_], "depth": float(rec["contact_depth"][j[0]])}
    if "contact_body" in rec:
        out["bodies"] = [int(x) for x in rec["contact_body"][j[0]]]
    return out


def robot_contact_summary(rec, step0, T, upto, robot=ROBOT):
    """重放步 < upto 的机器人–外界接触，按（机器人类别, 外界类别）汇总 → [{"robot", "other", "first_step", "first_substep", "last_step",
    "rows", "max_depth"}]，按第一次出现的先后排序。"""
    j, steps, subs = replay_contact_rows(rec, step0, T, robot)
    names, rid = rec["classes"], set(class_ids(rec, robot))
    out = {}
    for jj, s_, u_ in zip(j, steps, subs):
        if s_ >= upto:
            break
        a, b = (int(x) for x in rec["contact_class"][jj])
        r_, o_ = (a, b) if a in rid else (b, a)
        x = out.setdefault((names[r_], names[o_]), {"robot": names[r_], "other": names[o_], "first_step": int(s_), "first_substep": int(u_),
                                                   "last_step": int(s_), "rows": 0, "max_depth": 0.0})
        x["last_step"] = int(s_)
        x["rows"] += 1
        x["max_depth"] = max(x["max_depth"], float(rec["contact_depth"][jj]))
    return list(out.values())


def early_divergence(dev, t_lift, k, line):
    """离桌前的早期分叉（第二次修订）：dev = 逐步 TCP 差（下标 t = 第 t 步执行前），只看 t < t_lift。
    → None（没有超过 line）或 (种类, 第一次超线的步 t1)：t1 ≤ k → "无接触段的早期分叉"（硬停）；t1 > k → "接触后早期分叉"（联合标记）。"""
    ex = np.where(np.asarray(dev)[:t_lift] > line)[0]
    if not len(ex):
        return None
    t1 = int(ex[0])
    return ("无接触段的早期分叉" if t1 <= k else "接触后早期分叉"), t1


def finger_penetration(rec, mask=None):
    """手指与非机器人的接触里最大的穿透深度 → (深度（米）, 所在子步的行号或 None)。mask：只看这些子步行。"""
    cc, sub = rec["contact_class"], rec["contact_sub"]
    fin, rob = class_ids(rec, FINGERS), class_ids(rec, ROBOT)
    a_f, b_f = np.isin(cc[:, 0], fin), np.isin(cc[:, 1], fin)
    a_r, b_r = np.isin(cc[:, 0], rob), np.isin(cc[:, 1], rob)
    sel = (a_f & ~b_r) | (b_f & ~a_r)
    if mask is not None:
        sel &= mask[sub]
    if not sel.any():
        return 0.0, None
    j = np.argmax(np.where(sel, rec["contact_depth"], -1.0))
    return float(rec["contact_depth"][j]), int(sub[j])


def source_finger_penetration(scene, states):
    """源示教逐帧设状态（不推进物理）时手指与非机器人接触的最大穿透 → (深度（米）, 帧号)。scene 要开着子步记录器
    （借用它的刚体 → 类别表），并已恢复示教的设施摆放。"""
    rec = scene.substeps
    fin = [rec.classes.index(c) for c in FINGERS]
    rob = [rec.classes.index(c) for c in ROBOT]
    best, at = 0.0, None
    for t, flat in enumerate(states):
        scene.set_state(flat)
        cc, depth = rec.snapshot()
        sel = (np.isin(cc[:, 0], fin) & ~np.isin(cc[:, 1], rob)) | (np.isin(cc[:, 1], fin) & ~np.isin(cc[:, 0], rob))
        if sel.any() and depth[sel].max() > best:
            best, at = float(depth[sel].max()), t
    return best, at


def support_classes(rec, row, obj):
    """第 row 个子步时与 obj 接触的非机器人类别。"""
    cc, sub = rec["contact_class"], rec["contact_sub"]
    o, rob = rec["classes"].index(obj), class_ids(rec, ROBOT)
    out = set()
    for a, b in cc[sub == row]:
        for x, y in ((a, b), (b, a)):
            if x == o and y not in rob:
                out.add(rec["classes"][y])
    return out


def contact_violations(rec, step, windows, obj, support, bodies=False):
    """接触规则（见模块说明）。windows：[(1 或 2, a, L)]（重放步号）。返回违规列表 [(子步行号, 重放步号, 窗口, 原因)]，按时间排序。
    bodies = True（P4 的"继承 / 新增"用，默认关）：每条另带接触的刚体对 (较小的刚体号, 较大的刚体号)。"""
    names = rec["classes"]
    cc, sub = rec["contact_class"], rec["contact_sub"]
    o = names.index(obj)
    rob, grip = set(class_ids(rec, ROBOT)), set(class_ids(rec, GRIPPER))
    sup = {names.index(s) for s in support}
    out = []
    for w, a, L in windows:
        if L <= 0:
            continue
        in_w = (step[sub] >= a) & (step[sub] < a + L)
        for j in np.where(in_w)[0]:
            x, y = int(cc[j, 0]), int(cc[j, 1])
            if x in rob and y in rob:                                # 机器人自身之间的接触不算
                continue
            why = None
            for p, q in ((x, y), (y, x)):
                if w == 1:
                    if p in rob:
                        why = f"窗口1：机器人（{names[p]}）碰 {names[q]}"
                    elif p == o and q not in sup:
                        why = f"窗口1：被操作物体碰 {names[q]}（不是初始支撑）"
                else:
                    if p in rob and not (p in grip and q == o):
                        why = f"窗口2：{names[p]} 碰 {names[q]}"
                    elif p == o and q not in grip:
                        why = f"窗口2：被抓物体碰 {names[q]}"
                if why:
                    break
            if why:
                v = (int(sub[j]), int(step[sub[j]]), w, why)
                if bodies:
                    v += (tuple(sorted(int(b) for b in rec["contact_body"][j])),)
                out.append(v)
    out.sort()
    return out


def grasp_frames(rec, rows, obj):
    """逐步的 (p_eo [T, 3], R_eo [T, 3, 3])：TCP（grip site）系下被操作物体的位姿（第 0 个子步）。"""
    i = OBJECTS.index(obj)
    p_e, R_e = rec["tcp_pos"][rows], rec["tcp_mat"][rows]
    p_o = rec["obj_pos"][rows, i]
    q = rec["obj_quat"][rows, i]                                     # MuJoCo 的 wxyz
    R_o = np.stack([quat_to_mat([w[1], w[2], w[3], w[0]]) for w in q])
    p_eo = np.einsum("tji,tj->ti", R_e, p_o - p_e)
    R_eo = np.einsum("tji,tjk->tik", R_e, R_o)
    return p_eo, R_eo


def stability(p_eo, R_eo, t0, L):
    """(D_p（米）, D_R（弧度）)：W2 = [t0, t0 + L)。"""
    dp = np.linalg.norm(p_eo[t0:t0 + L] - p_eo[t0], axis=1).max()
    tr = np.einsum("ij,tij->t", R_eo[t0], R_eo[t0:t0 + L])            # tr(R_eo(t0)ᵀ R_eo(t))
    dr = np.arccos(np.clip((tr - 1) / 2, -1, 1)).max()
    return float(dp), float(dr)


def stability_curve(p_eo, R_eo, t0, L_max):
    """L = 1…L_max 的 (D_p, D_R)（窗口越长越大：累计最大值）。"""
    n = min(L_max, len(p_eo) - t0)
    dp = np.linalg.norm(p_eo[t0:t0 + n] - p_eo[t0], axis=1)
    tr = np.einsum("ij,tij->t", R_eo[t0], R_eo[t0:t0 + n])
    dr = np.arccos(np.clip((tr - 1) / 2, -1, 1))
    return np.maximum.accumulate(dp), np.maximum.accumulate(dr)


def unmoved_displacement(rec, step, objects):
    """重放期间（全部子步）每个物体相对重放第 0 步第 0 个子步的最大位移 {物体: 米}。"""
    meta = rec["meta"]
    m = step >= 0
    first = np.where(m & (meta[:, 1] == 0))[0][0]
    out = {}
    for o in objects:
        i = OBJECTS.index(o)
        out[o] = float(np.linalg.norm(rec["obj_pos"][m, i] - rec["obj_pos"][first, i], axis=1).max())
    return out
