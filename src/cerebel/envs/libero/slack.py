"""手臂离伸直还差多少，由机器人这边报（设计见 docs/gen2/elbow.md 第 3 节和登记 d）。包在场景外面，只给状态加两个键，别的键、仿真、别的接口都原样。默认不装。

    scene = ArmSlack(LiberoGoalScene(...))                          # readable=False：数照报，一直标成读不到
  arm_slack     FAR − 关节 4（弧度，双精度）。正的 = 肘在里侧，负的 = 已经翻过去
  arm_slack_ok  读得到没有
FAR 是这台臂（Franka Panda）肩到腕伸得最远时关节 4 的角度，照连杆尺寸算的（精算 −0.46700242），写死成 −0.467，不混着用。换一台臂，公式和数都要重新定。
读的是此刻的 qpos，不 forward，不推进物理。状态里的末端位置是环境观测给的，比关节角早约两个仿真子步，算同一个控制步的，不去对齐。
本模块不载入 LIBERO：场景由调用方给，只用它的 physics.data。
"""
FAR, JOINT = -0.467, "robot0_joint4"


class ArmSlack:
    """自己的东西都带 slack_ 开头，不挡住里面场景的。返回状态的四处都加：reset、step、state、hold。"""

    def __init__(self, scene, readable=True):
        self.slack_scene, self.slack_readable = scene, bool(readable)

    def __getattr__(self, name):
        if name.startswith("slack_"):                               # 还没放好的时候不要绕回自己
            raise AttributeError(name)
        return getattr(self.slack_scene, name)

    def slack_added(self, state):
        return {**state, "arm_slack": FAR - float(self.slack_scene.physics.data.get_joint_qpos(JOINT)), "arm_slack_ok": self.slack_readable}

    def reset(self, *args, **kw):
        return self.slack_added(self.slack_scene.reset(*args, **kw))

    def step(self, cmd):
        return self.slack_added(self.slack_scene.step(cmd))

    def state(self):
        return self.slack_added(self.slack_scene.state())

    def hold(self, n):
        return self.slack_added(self.slack_scene.hold(n))


if __name__ == "__main__":
    from types import SimpleNamespace as Sp

    class Bare:
        q = -1.25
        physics = property(lambda self: Sp(data=Sp(get_joint_qpos=lambda name: {JOINT: self.q}[name])))

        def state(self):
            return {"eef_pos": 1}
        reset = step = hold = lambda self, *a: self.state()
    x = ArmSlack(Bare())
    assert x.state() == x.reset() == x.step(0) == x.hold(3) == {"eef_pos": 1, "arm_slack": FAR + 1.25, "arm_slack_ok": True} and x.q == -1.25
    assert ArmSlack(Bare(), readable=False).state() == {"eef_pos": 1, "arm_slack": FAR + 1.25, "arm_slack_ok": False}
    print("肘的余量自检通过：四处返回的状态都多两个键，别的原样；读不到的只改标记")
