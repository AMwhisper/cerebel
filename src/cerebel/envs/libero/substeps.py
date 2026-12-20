"""子步接触记录器（默认关）：在每个策略步内部的 25 个仿真子步（每个 0.002 秒）上，记录接触对、穿透深度、TCP 与物体的位姿。

    scene = LiberoGoalScene(task_id, substeps=True)      # 或设环境变量 CEREBEL_SUBSTEPS=1（所有场景都开；核对用）
    scene.reset(...); scene.step(...)
    rec = scene.substeps                                 # SubstepRecorder；每次 reset 清空并重新挂到新的仿真上
    rec.arrays()                                         # 整理成数组（见 arrays 的说明）

时刻：robosuite 的 env.step 里每个子步依次是 sim.forward() → 控制器算力矩 → sim.step() → 更新观测。记录器挂在 sim.step 上，
在 mj_step 之前读 sim.data：此时 forward 刚算过，接触表、刚体与标记点的位姿都对应这个子步开始时的状态（同一时刻）。
一个策略步记 25 个子步；它的最后一个子步积分之后的状态，就是下一个策略步第 0 个子步记录的状态。
只读 sim.data 里已有的量（ncon、contact、site_xpos / site_xmat、xpos / xquat），不调用任何会改变仿真状态的函数，
所以开不开记录器，轨迹逐位相同（golden 与绝对模式短运行核对过）。

接触按所属刚体归类（CLASSES）：
  arm        机械臂：robot0_* 连杆（含 robot0_right_hand 法兰）、底座 mount0_*
  palm       夹爪的手掌：gripper0_right_gripper（hand_collision 所在的刚体）、gripper0_eef；与两指合起来就是夹爪
  finger_l   左指：gripper0_leftfinger、gripper0_finger_joint1_tip
  finger_r   右指：gripper0_rightfinger、gripper0_finger_joint2_tip
  物体名     akita_black_bowl_1、cream_cheese_1、wine_bottle_1、plate_1（按根刚体）
  设施名     wooden_cabinet_1、flat_stove_1、wine_rack_1（按根刚体，含抽屉、旋钮等部件）
  table      桌面
  world      其他（地面等）
穿透深度 = max(0, −dist)，dist 是 MuJoCo 接触表里两个 geom 的有符号距离（所有 geom 的 margin 为 0，接触表里的都是真接触）。
forces = True（默认关）：另记手指（finger_l / finger_r）接触的法向力（mujoco.mj_contactForce，只读 forward 已算好的约束力；
  记录时刻是子步开始、forward 之后，用的是上一子步的控制力矩），其他接触记 NaN。
detail = 物体名（默认 None = 关）：另记每个子步两指关节的位置与速度、4 个物体自由关节的速度（线速度世界系、角速度物体系，MuJoCo 的约定）、
  全部执行器的控制量 ctrl、约束求解器的迭代次数（各岛之和）；手指与这个物体的接触另记相对滑动速度
  （接触点上两个刚体速度之差去掉法向分量；刚体在一点的速度由 mujoco.mj_objectVelocity 得到，只读）。
probe = 物体名（默认 None = 关）：隐藏状态的快照（snapshots），每个是 {label, time, qacc_warmstart, warmstart_norm, solver_niter（各岛）,
  improvement / gradient（岛 0 最后一次迭代）, ctrl, **extra()}。自动记的时刻：环境重建后（attach 时）、注入扁平状态后第一次 forward 前
  （包一层 sim.set_state_from_flattened）、第一次 forward 后（包一层 sim.forward）、两指第一次同时接触这个物体的子步；
  其他时刻由调用方 mark(label) 记。extra：调用方给的函数（如夹爪的 current_action、OSC 的 initial_joint 与目标朝向）。
  这些包装只在调用原函数前后读数，不改变仿真。
"""
import numpy as np

ROBOT_ROOT = "robot0_base"
FINGERS = {"finger_l": ("gripper0_leftfinger", "gripper0_finger_joint1_tip"),
           "finger_r": ("gripper0_rightfinger", "gripper0_finger_joint2_tip")}
PALM = ("gripper0_right_gripper", "gripper0_eef")
ROBOT_CLASSES = ("arm", "palm", "finger_l", "finger_r")
KINDS = ("reset", "step", "hold")                                   # 记录发生在哪种 env.step 里
SUBSTEP_ENV = "CEREBEL_SUBSTEPS"                                    # 设成非空：所有场景都开记录器（核对用）


def solver_iters(d):
    """约束求解器的迭代次数（每个约束岛一个）。兼容：MuJoCo 3.x 是 solver_niter（按岛）与 nisland，2.3.x 是 solver_iter（一个数）。"""
    if hasattr(d, "solver_niter"):
        ni = int(d.nisland) if hasattr(d, "nisland") else 1
        return [int(x) for x in np.asarray(d.solver_niter)[:max(ni, 1)]]
    return [int(d.solver_iter)]


class SubstepRecorder:
    """见模块说明。objects / fixtures：{名字: 根刚体名}；tcp_site：控制器跟踪的 grip site。"""

    def __init__(self, objects, fixtures, tcp_site):
        self.objects, self.fixtures, self.tcp_site = dict(objects), dict(fixtures), tcp_site
        self.sim = None
        self._orig_step = None
        self.forces = False                                         # 手指接触的法向力（默认关）
        self.detail = None                                          # 物体名：逐子步的细节（默认关）
        self.probe = None                                           # 物体名：隐藏状态的快照（默认关）
        self.extra = None                                           # 快照里另加的量（调用方给的函数）
        self.clear()

    # ---------------- 挂上 / 取下 ----------------
    def attach(self, sim):
        """挂到（reset 之后新建的）仿真上：按名字建刚体 → 类别的表，用实例属性包一层 sim.step。清空之前的记录。"""
        self.detach()
        self.clear()
        m = sim.model
        names = [m.body_id2name(i) for i in range(m.nbody)]
        root = [m.body_id2name(int(m.body_rootid[i])) for i in range(m.nbody)]
        by_root = {r: name for name, r in {**self.objects, **self.fixtures}.items()}
        finger = {b: c for c, bs in FINGERS.items() for b in bs}
        cls = []
        for n, r in zip(names, root):
            if n in finger:
                cls.append(finger[n])
            elif n in PALM:
                cls.append("palm")
            elif r == ROBOT_ROOT:
                cls.append("arm")
            elif r in by_root:
                cls.append(by_root[r])
            elif r == "table":
                cls.append("table")
            else:
                cls.append("world")
        self.classes = tuple(dict.fromkeys((*ROBOT_CLASSES, *self.objects, *self.fixtures, "table", "world")))
        cid = {c: i for i, c in enumerate(self.classes)}
        self._body_class = np.array([cid[c] for c in cls])
        self._geom_body = np.array(m.geom_bodyid)
        self._obj_body = np.array([m.body_name2id(b) for b in self.objects.values()])
        self._tcp = m.site_name2id(self.tcp_site)
        self._finger_ids = [cid["finger_l"], cid["finger_r"]]
        self._cid = cid
        mm = m._model
        import mujoco
        jid = lambda n: mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, n)
        self._fj_qpos = [int(mm.jnt_qposadr[jid(n)]) for n in ("gripper0_finger_joint1", "gripper0_finger_joint2")]
        self._fj_dof = [int(mm.jnt_dofadr[jid(n)]) for n in ("gripper0_finger_joint1", "gripper0_finger_joint2")]
        self._obj_dof = [int(mm.body_dofadr[b]) for b in self._obj_body]
        self.sim = sim
        orig = type(sim).step

        def hooked(*args, **kwargs):
            self._record()
            return orig(sim, *args, **kwargs)
        sim.step = hooked
        self._orig_step = orig
        if self.probe is not None:                                  # 隐藏状态：环境重建后；注入扁平状态前后（只读数）
            self._snap("rebuilt")
            orig_set, orig_fwd = type(sim).set_state_from_flattened, type(sim).forward
            pending = {"v": False}

            def set_flat(*a, **k):
                r = orig_set(sim, *a, **k)
                self._snap("injected_before_forward")
                pending["v"] = True
                return r

            def fwd(*a, **k):
                r = orig_fwd(sim, *a, **k)
                if pending["v"]:
                    pending["v"] = False
                    self._snap("after_first_forward")
                return r
            sim.set_state_from_flattened, sim.forward = set_flat, fwd

    def detach(self):
        if self.sim is not None:
            for name in ("step", "set_state_from_flattened", "forward"):
                if name in vars(self.sim):
                    delattr(self.sim, name)                         # 去掉实例属性，回到类上的方法
        self.sim = None

    def clear(self):
        self.step_index, self.kind, self._sub = -1, "reset", 0
        self._meta, self._tcp_pos, self._tcp_mat, self._obj_pos, self._obj_quat = [], [], [], [], []
        self._c_sub, self._c_body, self._c_dist, self._c_force = [], [], [], []
        self._d_fq, self._d_fv, self._d_ov, self._d_ctrl, self._d_niter, self._c_slip = [], [], [], [], [], []
        self.snapshots, self._two_finger = [], False

    def begin_step(self, kind):
        """场景在每次 env.step 之前调用：策略步号加一，记下这一步的种类（reset 后落稳 / 策略步 / 保持）。"""
        assert kind in KINDS, kind
        self.step_index += 1
        self.kind, self._sub = kind, 0

    # ---------------- 记录 ----------------
    def _snap(self, label):
        """隐藏状态的快照（见模块说明的 probe）。"""
        d = self.sim.data._data
        niter = solver_iters(d)
        last = d.solver[max(niter[0] - 1, 0)] if niter and niter[0] > 0 else None
        snap = {"label": label, "time": float(d.time), "qacc_warmstart": np.array(d.qacc_warmstart).tolist(),
                "warmstart_norm": float(np.linalg.norm(d.qacc_warmstart)), "solver_niter": niter,
                "improvement": None if last is None else float(last.improvement),
                "gradient": None if last is None else float(last.gradient), "ctrl": np.array(d.ctrl).tolist()}
        if self.extra is not None:
            snap.update(self.extra())
        self.snapshots.append(snap)

    def _record_slip(self, d, body, n):
        """手指与 detail 物体的接触：接触点上的相对滑动速度（切向），其他接触记 NaN。"""
        import mujoco
        mm, md = self.sim.model._model, d._data
        con = md.contact
        cls = self._body_class[body]
        o = self._cid[self.detail]
        slip = np.full(len(body), np.nan)
        res = np.zeros(6)
        for k in range(len(body)):
            a, b = int(cls[k, 0]), int(cls[k, 1])
            if not ((a in self._finger_ids and b == o) or (b in self._finger_ids and a == o)):
                continue
            p, nrm = np.array(con.pos[k]), np.array(con.frame[k][:3])
            v = []
            for bid in body[k]:
                mujoco.mj_objectVelocity(mm, md, mujoco.mjtObj.mjOBJ_BODY, int(bid), res, 0)
                v.append(res[3:] + np.cross(res[:3], p - md.xpos[int(bid)]))
            rel = v[0] - v[1]
            slip[k] = float(np.linalg.norm(rel - (rel @ nrm) * nrm))
        self._c_slip.append(slip)

    def mark(self, label):
        """调用方在指定时刻记一个隐藏状态的快照（probe 开着时）。"""
        if self.probe is not None:
            self._snap(label)

    def _record(self):
        d = self.sim.data
        n = len(self._meta)
        self._meta.append((self.step_index, self._sub, KINDS.index(self.kind)))
        self._sub += 1
        self._tcp_pos.append(np.array(d.site_xpos[self._tcp]))
        self._tcp_mat.append(np.array(d.site_xmat[self._tcp]))
        self._obj_pos.append(np.array(d.xpos[self._obj_body]))
        self._obj_quat.append(np.array(d.xquat[self._obj_body]))
        if d.ncon:                                                   # 接触表按列读（长度 = ncon）
            con = d._data.contact
            g1, g2, dist = np.asarray(con.geom1), np.asarray(con.geom2), np.array(con.dist, dtype=np.float64)
            body = np.stack([self._geom_body[g1], self._geom_body[g2]], axis=1)
            self._c_sub.append(np.full(len(dist), n, dtype=np.int64))
            self._c_body.append(body)
            self._c_dist.append(dist)
            if self.detail is not None:
                self._record_slip(d, body, n)
            if self.probe is not None and not self._two_finger:
                o = self._cid[self.probe]
                cls = self._body_class[body]
                hit = {int(c) for a, b in cls if o in (a, b) for c in (a, b) if c in self._finger_ids}
                if len(hit) == 2:
                    self._two_finger = True
                    self._snap("two_finger_contact")
            if self.forces:
                import mujoco
                f = np.full(len(dist), np.nan)
                cls = self._body_class[body]
                fin = np.isin(cls, self._finger_ids).any(axis=1)
                buf = np.zeros(6)
                for k in np.where(fin)[0]:
                    mujoco.mj_contactForce(self.sim.model._model, d._data, int(k), buf)
                    f[k] = buf[0]
                self._c_force.append(f)
        if self.detail is not None:
            mm = self.sim.data._data
            self._d_fq.append(np.array(mm.qpos[self._fj_qpos]))
            self._d_fv.append(np.array(mm.qvel[self._fj_dof]))
            self._d_ov.append(np.stack([np.array(mm.qvel[a:a + 6]) for a in self._obj_dof]))
            self._d_ctrl.append(np.array(mm.ctrl))
            self._d_niter.append(int(sum(solver_iters(mm))))

    def snapshot(self):
        """当前 sim.data 里的接触（不记录、不推进）→ (contact_class [M, 2], 穿透深度 [M])。用于逐帧设状态的源示教。"""
        d = self.sim.data
        if not d.ncon:
            return np.zeros((0, 2), np.int64), np.zeros(0)
        con = d._data.contact
        g1, g2 = np.asarray(con.geom1), np.asarray(con.geom2)
        body = np.stack([self._geom_body[g1], self._geom_body[g2]], axis=1)
        return self._body_class[body], np.maximum(0.0, -np.array(con.dist, dtype=np.float64))

    def arrays(self):
        """整理成数组：
          meta [N, 3]（策略步号，子步号 0~24，种类 KINDS 的下标）；策略步号从 reset 后第一次 env.step 记为 0，
          tcp_pos [N, 3]、tcp_mat [N, 3, 3]（世界系 grip site）、obj_pos [N, 4, 3]、obj_quat [N, 4, 4]（wxyz，顺序同 objects），
          contact_sub [M]（所在子步在 meta 里的行号）、contact_body [M, 2]、contact_class [M, 2]（classes 的下标）、
          contact_depth [M]（穿透深度，米，≥ 0）、contact_dist [M]（原始有符号距离），classes（类别名）。"""
        body = np.concatenate(self._c_body).astype(np.int64) if self._c_body else np.zeros((0, 2), np.int64)
        dist = np.concatenate(self._c_dist) if self._c_dist else np.zeros(0)
        return {"meta": np.array(self._meta, dtype=np.int64).reshape(-1, 3),
                "tcp_pos": np.array(self._tcp_pos).reshape(-1, 3), "tcp_mat": np.array(self._tcp_mat).reshape(-1, 3, 3),
                "obj_pos": np.array(self._obj_pos).reshape(-1, len(self.objects), 3),
                "obj_quat": np.array(self._obj_quat).reshape(-1, len(self.objects), 4),
                "contact_sub": np.concatenate(self._c_sub) if self._c_sub else np.zeros(0, np.int64), "contact_body": body,
                "contact_class": self._body_class[body] if len(body) else body,
                "contact_depth": np.maximum(0.0, -dist), "contact_dist": dist, "classes": self.classes,
                "contact_force": np.concatenate(self._c_force) if self._c_force else np.full(len(dist), np.nan),
                "contact_slip": np.concatenate(self._c_slip) if self._c_slip else np.full(len(dist), np.nan),
                "finger_qpos": np.array(self._d_fq).reshape(-1, 2), "finger_qvel": np.array(self._d_fv).reshape(-1, 2),
                "obj_qvel": np.array(self._d_ov).reshape(-1, len(self.objects), 6), "ctrl": np.array(self._d_ctrl),
                "solver_niter": np.array(self._d_niter, dtype=np.int64)}


def class_pairs(arr, a, b):
    """接触里一边属于类别集合 a、另一边属于类别集合 b 的行（布尔数组）。a、b：类别名的集合。"""
    ca = np.isin(arr["contact_class"], [arr["classes"].index(x) for x in a if x in arr["classes"]])
    cb = np.isin(arr["contact_class"], [arr["classes"].index(x) for x in b if x in arr["classes"]])
    return (ca[:, 0] & cb[:, 1]) | (cb[:, 0] & ca[:, 1])


if __name__ == "__main__":                                          # 自检：短运行里开、关记录器，轨迹逐位相同
    from cerebel.envs.libero import LiberoGoalScene, state_digest
    out = {}
    for flag in (False, True):
        sc = LiberoGoalScene(6, substeps=flag)
        st = sc.reset(seed=7000)
        digs = [state_digest(st)]
        for t in range(5):
            st = sc.step(np.array([0.3, -0.2, -0.5, 0, 0, 0.1, -1.0 if t < 3 else 1.0]))
            digs.append(state_digest(st))
        out[flag] = digs
        if flag:
            a = sc.substeps.arrays()
            print(f"子步 {len(a['meta'])} 个（reset 落稳 {np.sum(a['meta'][:, 2] == 0)}、策略步 {np.sum(a['meta'][:, 2] == 1)}），"
                  f"接触 {len(a['contact_sub'])} 条；类别 {a['classes']}")
        sc.close()
    assert out[False] == out[True], "开记录器改变了轨迹"
    print("子步记录器自检通过：开、关记录器时 6 个状态的摘要逐位相同")
