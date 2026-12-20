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
"""
import numpy as np

ROBOT_ROOT = "robot0_base"
FINGERS = {"finger_l": ("gripper0_leftfinger", "gripper0_finger_joint1_tip"),
           "finger_r": ("gripper0_rightfinger", "gripper0_finger_joint2_tip")}
PALM = ("gripper0_right_gripper", "gripper0_eef")
ROBOT_CLASSES = ("arm", "palm", "finger_l", "finger_r")
KINDS = ("reset", "step", "hold")                                   # 记录发生在哪种 env.step 里
SUBSTEP_ENV = "CEREBEL_SUBSTEPS"                                    # 设成非空：所有场景都开记录器（核对用）


class SubstepRecorder:
    """见模块说明。objects / fixtures：{名字: 根刚体名}；tcp_site：控制器跟踪的 grip site。"""

    def __init__(self, objects, fixtures, tcp_site):
        self.objects, self.fixtures, self.tcp_site = dict(objects), dict(fixtures), tcp_site
        self.sim = None
        self._orig_step = None
        self.forces = False                                         # 手指接触的法向力（默认关）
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
        self.sim = sim
        orig = type(sim).step

        def hooked(*args, **kwargs):
            self._record()
            return orig(sim, *args, **kwargs)
        sim.step = hooked
        self._orig_step = orig

    def detach(self):
        if self.sim is not None and "step" in vars(self.sim):
            del self.sim.step                                        # 去掉实例属性，回到类上的 step
        self.sim = None

    def clear(self):
        self.step_index, self.kind, self._sub = -1, "reset", 0
        self._meta, self._tcp_pos, self._tcp_mat, self._obj_pos, self._obj_quat = [], [], [], [], []
        self._c_sub, self._c_body, self._c_dist, self._c_force = [], [], [], []

    def begin_step(self, kind):
        """场景在每次 env.step 之前调用：策略步号加一，记下这一步的种类（reset 后落稳 / 策略步 / 保持）。"""
        assert kind in KINDS, kind
        self.step_index += 1
        self.kind, self._sub = kind, 0

    # ---------------- 记录 ----------------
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
                "contact_force": np.concatenate(self._c_force) if self._c_force else np.full(len(dist), np.nan)}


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
