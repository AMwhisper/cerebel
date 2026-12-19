"""停滞检测：机械臂和所有物体、设施关节在一段时间内几乎没动（参数由 scripts/calibrate_stall.py 校准）。"""
import collections

import numpy as np

# 停滞检测的默认参数，由 scripts/calibrate_stall.py 在 550 段示教上校准（示教都是成功的，任何触发都是误报）：
# W ∈ {20, 40, 60}、D ∈ {0.5, 1, 2} 厘米中，W = 20 在三个 D 下都有误报（1 / 2 / 21 段），W = 40、60 全部为 0；
# 取误报为 0 且最灵敏的（W 最小，再取 D 最大）。W = 40 时零误报的 D 最大可到 3.74 厘米，2 厘米留有余量。
STALL_WINDOW = 40          # W：最近 W 步（20 Hz 下 2 秒）
STALL_DIST = 0.02          # D：末端在 W 步内的移动范围（米）
STALL_OBJ_TOL = 0.01       # 物体位置"没有明显变化"：每个物体 W 步内的移动范围 < 1 厘米
STALL_JOINT_TOL = 0.01     # 设施关节"没有明显变化"：每个关节 W 步内 max − min < 0.01（抽屉为米，旋钮为弧度）


def motion_range(x):
    """窗口内的移动范围：[W+1, ..., 3] 位置 → 包围盒对角线长度 ‖max − min‖（对最后一维求范数）。"""
    return np.linalg.norm(x.max(axis=0) - x.min(axis=0), axis=-1)


class StallDetector:
    """停滞检测：最近 W 步内（W+1 个状态）同时满足
        末端移动范围 < D，
        每个物体的移动范围 < obj_tol，
        每个设施关节 max − min < joint_tol。
    移动范围 = 位置包围盒的对角线长度。所有物体、所有关节用同一个规则，不区分是哪个物体。
    reset 之后满 W 步才可能触发（指令开始、重新下达、报告过一次停滞时 reset）。
    """

    def __init__(self, window=STALL_WINDOW, dist=STALL_DIST, obj_tol=STALL_OBJ_TOL, joint_tol=STALL_JOINT_TOL):
        self.window, self.dist, self.obj_tol, self.joint_tol = window, dist, obj_tol, joint_tol
        self.buf = collections.deque(maxlen=window + 1)

    def reset(self, state):
        self.buf.clear()
        self.buf.append(state)

    def push(self, state):
        """加入新状态，返回是否停滞。"""
        self.buf.append(state)
        if len(self.buf) <= self.window:                    # 不满 W 步
            return False
        r = self.ranges()
        return r["eef"] < self.dist and r["obj"] < self.obj_tol and r["joint"] < self.joint_tol

    def ranges(self):
        """窗口内的移动范围：末端、物体（最大的那个）、设施关节（最大的那个）。"""
        st = lambda k: np.stack([s[k] for s in self.buf])
        return {"eef": float(motion_range(st("eef_pos"))),
                "obj": float(motion_range(st("obj_pos")).max()),
                "joint": float(np.ptp(st("fixture_qpos"), axis=0).max())}
