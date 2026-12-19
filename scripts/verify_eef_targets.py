"""核对末端目标标签（cerebel.actions）：离线由 (实际末端位姿, 增量动作) 还原的控制器目标，与 robosuite 控制器自己算出的目标比较。

    python -u scripts/verify_eef_targets.py                 # 全部示教（约几分钟）
    python -u scripts/verify_eef_targets.py --tasks 0 --demos 3

独立来源：对每条示教的每一步，把仿真状态设成记录的 states[t]（不推进物理），强制控制器更新一次，在增量模式下调用
控制器自己的 set_goal(actions[t])，读出它内部的 goal_pos / goal_ori；离线的值只用提取文件里的 eef_pos、eef_quat、actions
（cerebel.actions.delta_targets，不经过 robosuite）。比较：
  位置    goal_pos 与 p*（世界系）的差
  朝向    goal_ori 与 R* · C 的夹角；C = R_hand^T · R_site（State 的 eef_quat 是手部刚体，控制器跟踪 grip site，见 actions.py）
"旋转全为 0"的步：robosuite 沿用上一步的目标朝向。示教开头连续几步旋转全零时，录制时控制器的"上一步目标"不可知：
离线约定用第 0 帧的实际朝向；核对时在每条示教的第 0 步调用控制器的 reset_goal()（目标 = 当时的实际位姿），按同一个约定比较。
这些"开头连续旋转全零"的步另行统计（假设录制开始时控制器的目标就是机械臂当时的位姿）。
另外核对：控制器读到的实际位姿（ee_pos、ee_ori_mat）与提取文件的 eef_pos、eef_quat · C；原始文件 obs/ee_pos[t-1]、
robot_states[t-1]（执行动作 t-1 之后 = states[t]）与提取文件的 eef_pos[t]、eef_quat[t]。
判据：位置误差最大值 < 1e-6 米，朝向误差最大值 < 1e-6 弧度。
"""
import argparse
import os

import h5py
import numpy as np

from cerebel.actions import delta_targets, quat_to_mat, rot_angle
from cerebel.config import ROOT, Config
from cerebel.envs.libero import LiberoGoalScene

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None)                        # 任务编号，逗号分隔（默认全部）
    ap.add_argument("--demos", type=int, default=None)              # 每个任务只看前几条示教
    args = ap.parse_args()
    cfg = Config()
    stats = dict(steps=0, demos=0, pos=0.0, ori=0.0, zero=0, lead=0, lead_demos=0, lead_ori=0.0, cur_pos=0.0, cur_ori=0.0,
                 raw_pos=0.0, raw_ori=0.0)
    with h5py.File(cfg.states_path, "r") as f:
        tasks = sorted(f.keys(), key=lambda k: f[k].attrs["task_id"])
        todo = [int(x) for x in args.tasks.split(",")] if args.tasks else range(len(tasks))
        for tid in todo:
            task = tasks[tid]
            g = f[task]
            scene = LiberoGoalScene(int(g.attrs["task_id"]))
            scene.reset(seed=0)
            ph = scene.physics
            C = ph.eef_rot_offset()
            ctrl = ph.arm_controller()
            assert ctrl.use_delta, "核对要在增量模式下做"
            raw = h5py.File(os.path.join(RAW_DIR, f"{task}_demo.hdf5"), "r")
            names = sorted(g.keys(), key=lambda s: int(s.split("_")[1]))[:args.demos]
            for dname in names:
                d, r = g[dname], raw["data"][dname]
                states, act = r["states"][()], d["actions"][()]
                assert np.array_equal(act, r["actions"][()]), "提取文件的动作与原始文件不同"
                ep, eq = d["eef_pos"][()], d["eef_quat"][()]
                P, Rs, Z = delta_targets(ep, quat_to_mat(eq), act)
                raw_ee, raw_rs = r["obs/ee_pos"][()], r["robot_states"][()]
                lead = int(np.argmin(Z)) if not Z.all() else len(Z)   # 开头连续旋转全零的步数
                stats["lead"] += lead
                stats["lead_demos"] += lead > 0
                for t in range(len(act)):
                    ph.set_flat_state(states[t])
                    ctrl.update(force=True)
                    if t == 0:
                        ctrl.reset_goal()                           # 目标 = 第 0 帧的实际位姿（与离线约定相同）
                    stats["cur_pos"] = max(stats["cur_pos"], float(np.abs(ctrl.ee_pos - ep[t]).max()))
                    stats["cur_ori"] = max(stats["cur_ori"], rot_angle(ctrl.ee_ori_mat, quat_to_mat(eq[t]) @ C))
                    if t > 0:
                        stats["raw_pos"] = max(stats["raw_pos"], float(np.abs(raw_ee[t - 1] - ep[t]).max()))
                        stats["raw_ori"] = max(stats["raw_ori"], rot_angle(quat_to_mat(raw_rs[t - 1, 5:9]), quat_to_mat(eq[t])))
                    ctrl.set_goal(act[t][:6])
                    e_pos = float(np.abs(ctrl.goal_pos - P[t]).max())
                    e_ori = rot_angle(ctrl.goal_ori, Rs[t] @ C)
                    if t < lead:                                    # 开头连续旋转全零：依赖录制开始时的目标（约定）
                        stats["lead_ori"] = max(stats["lead_ori"], e_ori)
                    stats["zero"] += int(Z[t])
                    stats["pos"], stats["ori"] = max(stats["pos"], e_pos), max(stats["ori"], e_ori)
                    stats["steps"] += 1
                stats["demos"] += 1
            raw.close()
            scene.close()
            print(f"  {task}：{len(names)} 条示教；到目前为止位置最大误差 {stats['pos']:.3g} 米，朝向 {stats['ori']:.3g} 弧度", flush=True)
    print(f"\n示教 {stats['demos']} 条，步数 {stats['steps']}")
    print(f"控制器目标 vs 离线还原：位置最大误差 {stats['pos']:.3g} 米，朝向最大误差 {stats['ori']:.3g} 弧度")
    print(f"旋转全为 0 的步（沿用上一步目标）：{stats['zero']} 步；其中示教开头连续旋转全零的 {stats['lead']} 步"
          f"（{stats['lead_demos']} 条示教），这些步的朝向最大误差 {stats['lead_ori']:.3g} 弧度（依赖\"录制开始时目标 = 实际位姿\"的约定）")
    print(f"控制器读到的实际位姿 vs 提取文件：位置 {stats['cur_pos']:.3g} 米，朝向（eef_quat · C）{stats['cur_ori']:.3g} 弧度")
    print(f"原始文件 obs/ee_pos[t-1]、robot_states[t-1] vs 提取文件 eef_pos[t]、eef_quat[t]：位置 {stats['raw_pos']:.3g} 米，"
          f"朝向 {stats['raw_ori']:.3g} 弧度")
    ok = stats["pos"] < 1e-6 and stats["ori"] < 1e-6
    print("判据（位置 < 1e-6 米、朝向 < 1e-6 弧度）：" + ("通过" if ok else "不通过"))


if __name__ == "__main__":
    main()
