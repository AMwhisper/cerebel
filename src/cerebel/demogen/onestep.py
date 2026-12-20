"""示教生成 v2 · P2.6 第二轮：单步检验（需要 LIBERO）。原始示教与自身对照共用同一个恢复函数 restore_and_step。

对一条轨迹（状态 s_0…s_T、增量动作 a_0…a_{T−1}）的第 t 步：
  1. 设置扁平状态 s_t，forward；
  2. 控制器 update(force=True)（读当前位姿）；
  3. 夹爪的 current_action 由前面的命令历史积分得到：从 GRIPPER_OPEN 出发，对 k = 0…t−1、每步 25 个子步，
     逐子步做 robosuite PandaGripper.format_action 的同一个运算 clip(c + [−1, 1]·0.01·sign(g_k), −1, 1)；
     前 8 步都是张开命令时（候选来源都是），t ≥ 8 的结果与初值无关；
  4. a_t 的旋转分量全为 0 时（OSC 这时不更新目标朝向），把 OSC 的目标朝向设为历史目标：取最近一个旋转非零的步 k，
     在状态 s_k 上 update(force=True) 后调用 OSC 自己的 set_goal(a_k) 得到 R*_k = exp([s_R·a_{R,k}]×)·R_k（与 OSC 相同的代码路径）；
  5. 增量模式下执行 a_t 一步，取这一步结束时的扁平状态，与 s_{t+1} 比较。
qacc_warmstart 不恢复（原始数据里没有），沿用上一次调用结束时的值；同一条轨迹按 t 递增的顺序调用，原始示教与自身对照的顺序相同。
有效步（valid_steps）：t ≥ 8，t ≤ T − 2，并排除"a_t 的旋转为 0、而 0…t−1 都没有非零旋转命令"的步。
误差（state_errors）：机械臂关节位置 ‖Δq‖（rad）、关节速度 ‖Δq̇‖（rad/s）、夹爪开度 |Δ(q₇ − q₈)|（毫米）、
  被操作物体位置 ‖Δp‖（毫米）、朝向夹角（度）、线速度 ‖Δv‖（毫米/秒）、角速度 ‖Δω‖（rad/s，换到世界系）。
"""
import numpy as np

from cerebel.actions import quat_to_mat, rot_angle
from cerebel.demogen.replay import GRIPPER_OPEN

SPEED, SUBSTEPS = 0.01, 25
ERR_KEYS = ("arm_q", "arm_qd", "grip_mm", "obj_pos_mm", "obj_rot_deg", "obj_lin_mmps", "obj_ang")


def gripper_accumulate(actions, t, init=GRIPPER_OPEN):
    """第 t 步开始时夹爪的 current_action（见模块说明的第 3 条，逐子步与 robosuite 同一个运算）。"""
    c = np.array(init, dtype=np.float64)
    for k in range(t):
        sg = np.sign(actions[k, 6])
        for _ in range(SUBSTEPS):
            c = np.clip(c + np.array([-1.0, 1.0]) * SPEED * sg, -1.0, 1.0)
    return c


def valid_steps(actions):
    T = len(actions)
    rot = np.any(actions[:, 3:6] != 0, axis=1)
    seen = np.cumsum(rot) > 0                                        # 0…t 里出现过非零旋转
    out = []
    for t in range(8, T - 1):
        if not rot[t] and not (t > 0 and seen[t - 1]):
            continue
        out.append(t)
    return out


def last_rot_step(actions, t):
    for k in range(t - 1, -1, -1):
        if np.any(actions[k, 3:6] != 0):
            return k
    return None


def restore_and_step(rp, states, actions, t):
    """见模块说明的第 1~5 条 → 这一步结束时的扁平状态。rp：增量模式的 Replayer（场景已按这条轨迹的设施摆放 reset 过）。"""
    ph = rp.scene.physics
    R_goal = None
    if not np.any(actions[t, 3:6] != 0):
        k = last_rot_step(actions, t)
        assert k is not None, "无效步：之前没有非零旋转"
        ph.set_flat_state(states[k])
        ctrl = ph.arm_controller()
        ctrl.update(force=True)
        ctrl.set_goal(np.asarray(actions[k][:6], dtype=np.float64))
        R_goal = np.array(ctrl.goal_ori)
    ph.set_flat_state(states[t])                                     # 1
    ctrl = ph.arm_controller()
    ctrl.update(force=True)                                          # 2
    rp.scene.env.env.robots[0].gripper.current_action = gripper_accumulate(actions, t)   # 3
    if R_goal is not None:
        ctrl.goal_ori = R_goal                                       # 4
    rp.scene.step(np.asarray(actions[t], dtype=np.float64))         # 5
    return np.array(ph.sim.get_state().flatten())


def state_errors(pred, true, nq, obj_qadr, obj_dofadr):
    """预测的扁平状态与真值的误差分量（见模块说明）。扁平状态 = [time, qpos(nq), qvel(nv)]。"""
    qp, qt = pred[1:1 + nq], true[1:1 + nq]
    vp, vt = pred[1 + nq:], true[1 + nq:]
    a, b = obj_qadr, obj_dofadr
    Rp = quat_to_mat([*qp[a + 4:a + 7], qp[a + 3]])                  # qpos 里自由关节的四元数是 wxyz
    Rt = quat_to_mat([*qt[a + 4:a + 7], qt[a + 3]])
    return {"arm_q": float(np.linalg.norm(qp[:7] - qt[:7])), "arm_qd": float(np.linalg.norm(vp[:7] - vt[:7])),
            "grip_mm": 1000 * float(abs((qp[7] - qp[8]) - (qt[7] - qt[8]))),
            "obj_pos_mm": 1000 * float(np.linalg.norm(qp[a:a + 3] - qt[a:a + 3])), "obj_rot_deg": float(np.degrees(rot_angle(Rp, Rt))),
            "obj_lin_mmps": 1000 * float(np.linalg.norm(vp[b:b + 3] - vt[b:b + 3])),
            "obj_ang": float(np.linalg.norm(Rp @ vp[b + 3:b + 6] - Rt @ vt[b + 3:b + 6]))}
