"""C3 第二步（"open the middle drawer of the cabinet"）的逐回合统计与失败分类（只读，不载入 LIBERO，可以离线分析已有结果）。

输入是 run_chain.py 的 results.json 里的一个回合，需要逐步记录 world（设施关节、夹爪、物体位姿）、traj、contacts、route_geom。
只统计阶段 1 完成、进入了阶段 2 的回合；"阶段 2 开始" = 移位结束、策略开始动的那一步（policy2_start）。
使用者：scripts/c3_world.py（按酒瓶实际高度分组、汇总表）、scripts/traj_classify.py（轨迹归类）。

失败类型（依次判断，阶段 2 失败的回合）：
  拉开不足          中层抽屉拉开过 ≥ PULLED（2 厘米），但没到 open 门槛（约 14 厘米）
  中层抽屉处没拉开  机械臂碰中层抽屉（面板或把手）≥ TOUCH_STEPS（20 步）
  停在上层抽屉      碰上层抽屉 ≥ TOUCH_STEPS 步
  离开柜子          以上都不是
另记  早接触 = 策略开始后不到 EARLY（50）步就碰到柜子（与 route_metrics.py 相同）；
      合爪 = 两指间距（两指关节位置之差）< CLOSED（2 厘米）。训练示教"打开中层抽屉"里两指间距最小 3.9 厘米，从不合爪。
      high = 阶段 2 开始时酒瓶高于 HIGH_Z（1.10 米），即仍在酒架上。
"""
import collections

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.evaluation.contacts import EARLY                      # 早接触的步数门槛
from cerebel.evaluation.metrics import HIGH_Z                       # 酒瓶高于它算在酒架上

# run_chain.py 的 world 行：[步, 设施关节 4（上 / 中 / 下抽屉、旋钮）, 夹爪 2, 物体位置 4×3, 物体四元数 xyzw 4×4]
FIX, GRIP, POS, QUAT = slice(1, 5), slice(5, 7), slice(7, 19), slice(19, 35)
OBJ = ["bowl", "cheese", "bottle", "plate"]                         # OBJECTS 顺序
BOTTLE = OBJ.index("bottle")
FIRST_INSTR = "put the wine bottle on the rack"
PULLED = 2.0                                                        # 厘米
TOUCH_STEPS = 20
CLOSED = 2.0                                                        # 厘米
KINDS = ("拉开不足", "中层抽屉处没拉开", "停在上层抽屉", "离开柜子")


def tilt_deg(q):
    """物体 z 轴与竖直方向的夹角（度），q 为 xyzw。"""
    return float(np.degrees(np.arccos(np.clip(Rotation.from_quat(q).as_matrix()[2, 2], -1, 1))))


def episode(e):
    """一个回合的阶段 2 统计；阶段 1 没完成或没进入阶段 2 时返回 None。"""
    st = e["stages"]
    if not (st[0]["done"] and st[1]["reached"]):
        return None
    p0 = e["policy2_start"]
    W = np.array([w for w in e["world"] if w[0] >= p0])
    T = (W[:, 0] - p0).astype(int)
    traj = {t[0]: t for t in e["traj"]}
    eef = np.array([traj[int(s)][3:6] for s in W[:, 0]])
    opened = -100 * W[:, FIX]                                       # 抽屉拉开量（厘米；关节为负 = 拉开）
    g = e["route_geom"]
    n = np.array(g["n"])                                            # 中层抽屉的拉开方向（世界坐标）
    q_mid = W[:, FIX][:, 1]
    handle = np.array(g["handle"])[None] - (q_mid - q_mid[0])[:, None] * n[None]   # 把手随抽屉移动
    d = np.linalg.norm(eef - handle, axis=1) * 100
    i = int(np.argmin(d))
    width = (W[:, GRIP][:, 0] - W[:, GRIP][:, 1]) * 100
    pos = W[:, POS].reshape(-1, 4, 3)
    quat = W[:, QUAT].reshape(-1, 4, 4)
    dist_obj = np.linalg.norm(eef[:, None] - pos, axis=2) * 100
    closed = np.where(width < CLOSED)[0]
    close_at = None
    if len(closed):
        j = int(np.argmin(dist_obj[closed[0]]))
        close_at = (int(T[closed[0]]), OBJ[j], round(float(dist_obj[closed[0], j]), 1))
    touch = collections.Counter()
    first = None
    for c in e["contacts"]:
        if c[0] <= p0 or c[2] != "p":                               # 只看阶段 2 策略在动的步
            continue
        cab = {l.split(":")[0] for l in c[3] if l.startswith("wooden_cabinet_1")}
        if cab and first is None:
            first = c[0] - p0
        touch.update(cab)
    x = dict(ep=e["episode"], success=st[1]["done"], pred=bool(e["first_goal_after_reposition"]),
             bottle_pos=pos[0, BOTTLE], bottle_tilt=tilt_deg(quat[0, BOTTLE]),
             mid_max=float(opened[:, 1].max()), top_max=float(opened[:, 0].max()), bot_max=float(opened[:, 2].max()),
             handle_d=float(d[i]), handle_t=int(T[i]), handle_dz=float((eef[i, 2] - handle[i, 2]) * 100),
             touch_mid=touch["wooden_cabinet_1_cabinet_middle"], touch_top=touch["wooden_cabinet_1_cabinet_top"],
             first_contact=first, early=first is not None and first < EARLY,
             closed=bool(len(closed)), close_at=close_at, width_min=float(width.min()),
             moved={o: round(float(np.linalg.norm(pos[:, j] - pos[0, j], axis=1).max() * 100), 1) for j, o in enumerate(OBJ)})
    x["high"] = bool(x["bottle_pos"][2] > HIGH_Z)
    if x["success"]:
        x["kind"] = "成功"
    elif x["mid_max"] >= PULLED:
        x["kind"] = "拉开不足"
    elif x["touch_mid"] >= TOUCH_STEPS:
        x["kind"] = "中层抽屉处没拉开"
    elif x["touch_top"] >= TOUCH_STEPS:
        x["kind"] = "停在上层抽屉"
    else:
        x["kind"] = "离开柜子"
    return x
