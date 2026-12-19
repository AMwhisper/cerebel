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
