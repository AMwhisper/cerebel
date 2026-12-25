"""LIBERO / MuJoCo 专用工具的入口：通用的 Scene 协议之外，直接操作物理仿真。

只给离线工具和评估方的记录用（提取、增强、路线与接触统计），运行时（中间层、上层）不用。
脚本里不再直接写 scene.env.env.*：要用到仿真内部的地方都经过这里，以后换仿真时一眼能看出哪些工具是 LIBERO 专用的。

    ph = scene.physics
    ph.model / ph.data          robosuite 包装的 MuJoCo 模型与数据（name2id 等方法）
    ph.mj_model / ph.mj_data    原始的 mjModel / mjData（给 mujoco.mj_* 函数）
    ph.set_flat_state(flat)     设置展平状态 [time, qpos, qvel] 并 forward（不重新生成观测）
    ph.robot_root_body()        机械臂根刚体名
    ph.object_root_body(name)   自由物体的根刚体名
    ph.fixture_roots()          {设施名: 根刚体名}
    ph.grasped(object_name)     robosuite 的抓取判断：夹爪两侧指垫都接触到这个物体
    ph.contacts_of(object_name) 与这个自由物体接触的其他刚体（按根刚体名：table、设施的 *_main、robot0_base、别的物体）
    ph.translate_object(name, dpos)  把自由物体平移 dpos（世界系，米），速度清零并 forward（诊断用：真实挪动物体）
    ph.arm_controller()         机械臂的控制器对象（robosuite 的 OSC；核对动作标签用，读它的 goal_pos / goal_ori）
    ph.eef_rot_offset()         C = R_hand^T · R_site：State 里 eef_quat（手部刚体）到控制器跟踪的 grip site（TCP）的固定旋转，
                                直接从模型读（StateSpec.tcp_offset 由它得到；verify_eef_targets.py 用它做独立核对）
    ph.set_control_delta(flag)  OSC_POSE 用增量（True）还是绝对（False）命令；下一次 reset 重建机械臂与控制器时生效
    ph.controller_eef_pose()    控制器下一次 set_goal 会读到的 grip site 位姿（先 forward；robosuite 每个子步开始时也这样做）
    ph.gripper_touches(name)    夹爪（gripper 的刚体）此刻是否接触这个自由物体
    ph.flat_state()             展平的仿真状态 [time, qpos, qvel]（只读，不 forward）
    ph.gripper_action()         夹爪的累积状态 current_action（robosuite 每步在它上面累加开合命令；还没有时为 None）
    ph.predicate_geometry(object_name, site_name)  LIBERO 区域谓词此刻读到的几何：物体 body_xpos、区域 site_xpos / site_xmat（只读，不 forward）
每次访问都重新取仿真：scene.reset 的 hard_reset 会重建仿真，不能长期持有旧的 sim。
"""


class LiberoPhysics:
    def __init__(self, scene):
        self._scene = scene

    @property
    def _env(self):                         # robosuite 层的环境（LIBERO 的 OffScreenRenderEnv 包了一层）
        return self._scene.env.env

    @property
    def sim(self):
        return self._env.sim

    @property
    def model(self):
        return self.sim.model

    @property
    def data(self):
        return self.sim.data

    @property
    def mj_model(self):
        return self.sim.model._model

    @property
    def mj_data(self):
        return self.sim.data._data

    def forward(self):
        self.sim.forward()

    def set_flat_state(self, flat):
        """设置展平状态 [time, qpos, qvel] 并 forward；不推进物理，也不重新生成观测（与 scene.set_state 不同）。"""
        self.sim.set_state_from_flattened(flat)
        self.sim.forward()

    def robot_root_body(self):
        return self._env.robots[0].robot_model.root_body

    def object_root_body(self, name):
        return self._env.objects_dict[name].root_body

    def fixture_roots(self):
        """{设施名: 根刚体名}，顺序同 LIBERO 的 fixtures_dict。"""
        return {name: f.root_body for name, f in self._env.fixtures_dict.items()}

    def grasped(self, object_name):
        """robosuite 的 _check_grasp：夹爪两侧指垫都接触到这个物体。"""
        e = self._env
        return bool(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=e.objects_dict[object_name]))

    def _free_joint(self, object_name):
        """自由物体根刚体上的自由关节 → (qpos 起始下标, qvel 起始下标)。"""
        m = self.model
        jid = int(m.body_jntadr[m.body_name2id(self.object_root_body(object_name))])
        assert int(m.jnt_type[jid]) == 0, f"{object_name} 的根刚体不是自由关节"
        return int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])

    def contacts_of(self, object_name):
        """当前与自由物体 object_name 接触的其他刚体，按根刚体名返回集合（如 {"table"}）。
        所有 geom 的 margin 为 0，接触表里的都是真接触。"""
        m, d = self.model, self.data
        own = int(m.body_name2id(self.object_root_body(object_name)))
        out = set()
        for c in d.contact[:d.ncon]:
            r1, r2 = int(m.body_rootid[m.geom_bodyid[c.geom1]]), int(m.body_rootid[m.geom_bodyid[c.geom2]])
            if r1 == own and r2 != own:
                out.add(m.body_id2name(r2))
            elif r2 == own and r1 != own:
                out.add(m.body_id2name(r1))
        return out

    def translate_object(self, object_name, dpos):
        """把自由物体平移 dpos（世界系，米），朝向不变，速度清零，forward；不推进物理，也不重新生成观测。"""
        a, v = self._free_joint(object_name)
        d = self.mj_data
        d.qpos[a:a + 3] += dpos
        d.qvel[v:v + 6] = 0.0
        self.forward()

    def arm_controller(self):
        """机械臂的控制器（robosuite OSC）。每次 robot.reset 都会按配置重建，不要长期持有。"""
        return self._env.robots[0].controller

    def eef_rot_offset(self):
        """C = R_hand^T · R_site（3×3）：State 的 eef_quat 是手部刚体（robot_model.eef_name）的朝向，控制器跟踪的是
        grip site（controller.eef_name）的朝向，两者在同一个刚体链上，只差一个固定旋转：R_site = R_hand · C。"""
        import numpy as np
        rob, m, d = self._env.robots[0], self.model, self.data
        Rh = np.array(d.body_xmat[m.body_name2id(rob.robot_model.eef_name)]).reshape(3, 3)
        Rs = np.array(d.site_xmat[m.site_name2id(rob.controller.eef_name)]).reshape(3, 3)
        return Rh.T @ Rs

    def set_control_delta(self, flag):
        """OSC_POSE 的 control_delta。hard reset 会按 env.robot_configs 重新创建机械臂和控制器，所以改那里的配置，
        下一次 env.reset() 起生效（robosuite/environments/robot_env.py 的 _load_robots）。"""
        for cfg in self._env.robot_configs:
            cfg["controller_config"]["control_delta"] = bool(flag)

    def controller_eef_pose(self):
        """控制器下一次 set_goal 会读到的末端（grip site）位姿 (位置, 旋转矩阵)，世界系。
        robosuite 每个子步开始时先 sim.forward() 再算控制，这里同样先 forward（不改状态）。
        注意：State 里的 eef_pos / eef_quat 是 robosuite 的观测，比这个早约 2 个仿真子步（观测按 20 Hz 采样，不在控制步的最后一个子步）。"""
        import numpy as np
        self.sim.forward()
        ctrl, m, d = self.arm_controller(), self.model, self.data
        i = m.site_name2id(ctrl.eef_name)
        return np.array(d.site_xpos[i]), np.array(d.site_xmat[i]).reshape(3, 3)

    def gripper_touches(self, object_name):
        """夹爪（名字以 gripper 的 naming_prefix 开头的刚体）此刻是否与自由物体 object_name 接触（只读接触表）。"""
        m, d = self.model, self.data
        own = int(m.body_name2id(self.object_root_body(object_name)))
        prefix = self._env.robots[0].gripper.naming_prefix
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for a, b in ((b1, b2), (b2, b1)):
                if int(m.body_rootid[a]) == own and (m.body_id2name(b) or "").startswith(prefix):
                    return True
        return False

    def flat_state(self):
        """展平的仿真状态 [time, qpos, qvel]，只读，不 forward。"""
        import numpy as np
        return np.array(self.sim.get_state().flatten())

    def gripper_action(self):
        """夹爪的累积状态 current_action（robosuite 的 format_action 每步累加并截断），读法同 demogen/replay.py 的 full_snapshot。"""
        import numpy as np
        a = getattr(self._env.robots[0].gripper, "current_action", None)
        return None if a is None else np.array(a, dtype=np.float64)

    def predicate_geometry(self, object_name, site_name):
        """LIBERO 的 In / On（区域类目标）此刻读到的几何 → (物体 body_xpos [3], 区域 site_xpos [3], site_xmat [3, 3])。
        直接读 sim.data，不 forward：robosuite 最后一个子步积分之后没有再 forward，这里读到的是那个子步开始时的几何，与谓词用的相同。"""
        import numpy as np
        d = self.data
        return (np.array(d.body_xpos[self._env.obj_body_id[object_name]]), np.array(d.get_site_xpos(site_name)),
                np.array(d.get_site_xmat(site_name)).reshape(3, 3))
