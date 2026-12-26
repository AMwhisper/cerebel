"""手臂的子步记录器（移位卡住的诊断用，设计见 docs/gen2/reposition_jam.md 第 4 节）：关节、控制器、力矩、限位的约束行、机器人的全部接触。只读仿真。

    arm = ArmRecorder(scene.physics)           # reset 落稳之后；仿真是 reset 时新建的，不能提前
    arm.attach()                               # 包住这个仿真的 sim.step（在子步接触记录器的外面一层）
    ... 每个策略步 25 个子步 ...
    arrays = arm.finish()                      # 取下，返回数组，键都以 jam_ 开头

时刻：robosuite 的每个子步依次是 sim.forward() → 控制器算力矩、写 ctrl → sim.step()。mj_step 先用这时的 ctrl 重新做一次前向计算，再积分。
  调用 sim.step 之前复制：关节角和速度、控制器的目标和它读到的末端位姿、肩和腕的位置、请求力矩、裁剪后的力矩。都对应这个子步开始时的状态。
  sim.step 返回时读：约束行、接触和法向力、qfrc_constraint、qfrc_actuator。它们来自 mj_step 内部的那次前向计算，即同一个状态、同一组力矩；
    积分只改 qpos / qvel，不改这些量。（sim.step 之前读到的力用的是上一个子步的 ctrl，不能用。）
子步号 n 从 attach 之后第一个子步数起，从 0 数；第 t 个策略步（从 1 数）的子步是 n = 25(t−1) … 25t−1。

数组（N = 子步数，关节 7 列依次是关节 1～7）：
  jam_q、jam_qd [N, 7]                    角度（弧度）、速度
  jam_goal_pos [N, 3]、jam_goal_ori [N, 3, 3]、jam_ee_pos [N, 3]、jam_ee_ori [N, 3, 3]   控制器的目标、它这个子步读到的末端（grip site，世界系）
  jam_shoulder、jam_wrist [N, 3]          关节 2、关节 6 的轴上的点（世界系）
  jam_tau_req、jam_tau_ctrl [N, 7]        controller.torques（裁剪之前）、ctrl（裁剪之后）；jam_tau_range [7, 2] 是上下限
  jam_qfrc_constraint、jam_qfrc_actuator [N, 7]   总约束力、执行器实际作用的力矩（牛·米）
  jam_limit_sub / joint / side / force / dist [L]   限位的约束行，一行一条，不管哪个关节（手指、抽屉、旋钮也在内）：子步号；关节（jam_joints 的下标）；
                                          +1 上限、−1 下限；反力（≥ 0，牛·米或牛）；离限位的距离（负 = 越过）。有这一行就记，反力可以是 0
  jam_contact_sub [C]、jam_contact_body [C, 2]（jam_bodies 的下标）、jam_contact_force [C]、jam_contact_dist [C]   至少一边是机器人的接触点，一点一条
  jam_joints、jam_joint_range、jam_bodies、jam_links（link3～link6 相对上一节的位置，核对肘部尺寸用）
限位从约束行直接认：类型 mjCNSTR_LIMIT_JOINT，编号 efc_id 就是关节。上下限看这一行的雅可比：MuJoCo 的上限行在这个关节上是 −1，下限行是 +1。
"""
import numpy as np

ARM = tuple(f"robot0_joint{i}" for i in range(1, 8))
LINKS = ("robot0_link3", "robot0_link4", "robot0_link5", "robot0_link6")
ROBOT_ROOT = "robot0_base"


def limit_rows(m, d):
    """这一次前向计算里的限位约束行 → (关节编号 [L], +1 上限 / −1 下限 [L], 反力 [L], 离限位的距离 [L])。m、d：mjModel、mjData。"""
    import mujoco
    row = np.flatnonzero(np.asarray(d.efc_type) == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)) if d.nefc else np.zeros(0, int)
    if not len(row):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
    if mujoco.mj_isSparse(m):
        raise RuntimeError("约束雅可比是稀疏的，这里只认稠密的")
    joint = np.array(d.efc_id)[row]
    jac = np.asarray(d.efc_J).reshape(d.nefc, m.nv)[row, m.jnt_dofadr[joint]]
    if not np.all(np.abs(jac) == 1):
        raise RuntimeError(f"限位行的雅可比不是 ±1：{jac}")
    return joint, np.where(jac < 0, 1, -1), np.array(d.efc_force)[row], np.array(d.efc_pos)[row]


def normal_forces(m, d, rows):
    """接触表里这几行的法向力（牛）。"""
    import mujoco
    out, buf = np.zeros(len(rows)), np.zeros(6)
    for i, k in enumerate(rows):
        mujoco.mj_contactForce(m, d, int(k), buf)
        out[i] = buf[0]
    return out


class ArmRecorder:
    def __init__(self, physics):
        import mujoco
        self.sim, self.ctrl = physics.sim, physics.arm_controller()
        self.m, self.d = physics.mj_model, physics.mj_data
        m, name = self.m, lambda kind, n: [mujoco.mj_id2name(self.m, kind, i) for i in range(n)]
        self.joints, self.bodies = name(mujoco.mjtObj.mjOBJ_JOINT, m.njnt), name(mujoco.mjtObj.mjOBJ_BODY, m.nbody)
        jid = [self.joints.index(j) for j in ARM]
        self.qpos, self.dof = m.jnt_qposadr[jid].copy(), m.jnt_dofadr[jid].copy()
        self.act = np.array([int(np.flatnonzero(m.actuator_trnid[:, 0] == j)[0]) for j in jid])
        if list(self.ctrl.qpos_index) != self.qpos.tolist() or list(self.ctrl.qvel_index) != self.dof.tolist():
            raise RuntimeError("控制器管的关节与关节 1～7 对不上")
        self.shoulder, self.wrist = jid[1], jid[5]
        self.robot = m.body_rootid == self.bodies.index(ROBOT_ROOT)  # 每个刚体是不是机器人的（含底座和安装架）
        self.rows, self.limit, self.contact, self.n = {}, [], [], 0
        self.prev = None

    # ---------------- 挂上 / 取下 ----------------
    def attach(self):
        self.had, self.prev = "step" in vars(self.sim), self.sim.step

        def hooked(*args, **kwargs):
            self._before()
            out = self.prev(*args, **kwargs)
            self._after()
            self.n += 1
            return out
        self.sim.step = hooked

    def finish(self):
        """取下，回到挂上之前的 sim.step，返回数组。"""
        if self.had:
            self.sim.step = self.prev
        else:
            del self.sim.step
        return self.arrays()

    # ---------------- 记录 ----------------
    def _add(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(np.array(v, dtype=np.float64))

    def _before(self):
        d, c = self.d, self.ctrl
        self._add(q=d.qpos[self.qpos], qd=d.qvel[self.dof], goal_pos=c.goal_pos, goal_ori=c.goal_ori, ee_pos=c.ee_pos, ee_ori=c.ee_ori_mat,
                  shoulder=d.xanchor[self.shoulder], wrist=d.xanchor[self.wrist], tau_req=c.torques, tau_ctrl=d.ctrl[self.act])

    def _after(self):
        m, d = self.m, self.d
        self._add(qfrc_constraint=d.qfrc_constraint[self.dof], qfrc_actuator=d.qfrc_actuator[self.dof])
        joint, side, force, dist = limit_rows(m, d)
        if len(joint):
            self.limit.append((np.full(len(joint), self.n), joint, side, force, dist))
        if d.ncon:
            con = d.contact
            body = np.stack([m.geom_bodyid[np.asarray(con.geom1)], m.geom_bodyid[np.asarray(con.geom2)]], axis=1)
            hit = np.flatnonzero(self.robot[body].any(1))
            if len(hit):
                self.contact.append((np.full(len(hit), self.n), body[hit], normal_forces(m, d, hit), np.array(con.dist, dtype=np.float64)[hit]))

    def arrays(self):
        join = lambda parts, i, empty: np.concatenate([p[i] for p in parts]) if parts else empty
        none = np.zeros(0)
        ls, lj, lk, lf, ld = (join(self.limit, i, none) for i in range(5))
        cs, cb, cf, cd = (join(self.contact, i, np.zeros((0, 2)) if i == 1 else none) for i in range(4))
        m = self.m
        return {**{f"jam_{k}": np.array(v) for k, v in self.rows.items()},
                "jam_limit_sub": ls.astype(np.int64), "jam_limit_joint": lj.astype(np.int16), "jam_limit_side": lk.astype(np.int8), "jam_limit_force": lf, "jam_limit_dist": ld,
                "jam_contact_sub": cs.astype(np.int64), "jam_contact_body": cb.astype(np.int16), "jam_contact_force": cf, "jam_contact_dist": cd,
                "jam_tau_range": m.actuator_ctrlrange[self.act].copy(), "jam_joints": np.array(self.joints), "jam_joint_range": m.jnt_range.copy(),
                "jam_bodies": np.array(self.bodies), "jam_links": m.body_pos[[self.bodies.index(b) for b in LINKS]].copy()}
