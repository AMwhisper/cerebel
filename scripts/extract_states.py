"""回放 LIBERO-Goal 原始示教，提取中间层需要的全部状态。

原始 hdf5 里只有图像和机器人自身状态，没有物体和设施的位姿。
但每一步都存了完整的仿真状态 states（79 维），把它设回仿真，就能读出任何想要的量。

设施（柜子、炉灶、酒架）的摆放不在 states 里：LIBERO 每次 reset 都在 BDDL 给定的小区域内随机放置它们，
录制时的实际位置只记在每条示教的 model_file（MuJoCo XML）里。所以每条示教回放前，
先按它的 model_file 把设施放回录制时的位置（LiberoGoalScene.use_demo_fixtures），再逐帧设置 states。
读取用 LiberoGoalScene.set_state，与运行时读状态是同一个函数（envs/libero/scene.py 的 read_state）。
（v1 数据没有这一步：同一任务的所有示教共用一次随机摆放，标记点平均偏差 12 毫米、最大 25 毫米。）

用法：
    python scripts/extract_states.py                 # 处理全部 10 个任务
    python scripts/extract_states.py --tasks 0 7     # 只处理指定编号的任务（调试用）
    python scripts/extract_states.py --max_demos 2   # 每个任务只处理前 2 条示教（调试用）

输出：data/cerebel/libero_goal_states.hdf5
    <任务名>/attrs["language"]                       语言指令
    <任务名>/demo_k/actions             [T, 7]       示教动作
    <任务名>/demo_k/obj_pos             [T, 4, 3]    4 个可移动物体的位置（世界坐标，米）
    <任务名>/demo_k/obj_quat            [T, 4, 4]    4 个可移动物体的朝向（四元数，xyzw）
    <任务名>/demo_k/site_pos            [T, 7, 3]    7 个设施标记点的位置
    <任务名>/demo_k/fixture_qpos        [T, 4]       3 个抽屉的滑动距离 + 炉灶旋钮转角
    <任务名>/demo_k/eef_pos             [T, 3]       末端位置
    <任务名>/demo_k/eef_quat            [T, 4]       末端朝向（四元数，xyzw）
    <任务名>/demo_k/gripper_qpos        [T, 2]       两根手指的位置
不做任何归一化或表示转换（比如四元数 → 6D），这些留给训练时的 data/libero_goal.py 决定。
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

from cerebel.envs.libero import LiberoGoalScene, suite_tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/LIBERO-datasets/libero_goal")
    parser.add_argument("--out", default="data/cerebel/libero_goal_states.hdf5")
    parser.add_argument("--tasks", type=int, nargs="*", default=None)
    parser.add_argument("--max_demos", type=int, default=None)
    args = parser.parse_args()

    tasks = suite_tasks()
    task_ids = args.tasks if args.tasks else list(range(len(tasks)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.out, "a") as fout:            # "a"：追加模式，可以分几次处理不同任务
        for tid in task_ids:
            task = tasks[tid]
            src = Path(args.data_dir) / f"{task.name}_demo.hdf5"
            print(f"\n[{tid}] {task.language}\n    读取 {src.name}")
            if task.name in fout:
                del fout[task.name]                   # 重新处理时覆盖旧结果
            gout = fout.create_group(task.name)
            gout.attrs["language"] = task.language
            gout.attrs["task_id"] = tid

            scene = LiberoGoalScene(tid)                    # 与运行时相同的环境构造和状态读取
            max_err = 0.0
            with h5py.File(src, "r") as fin:
                demos = sorted(fin["data"].keys(), key=lambda s: int(s.split("_")[1]))
                if args.max_demos:
                    demos = demos[: args.max_demos]
                for dname in demos:
                    d = fin["data"][dname]
                    states = d["states"][()]
                    scene.use_demo_fixtures(d.attrs["model_file"])    # 录制时的设施位置
                    frames = [scene.set_state(s) for s in states]

                    dout = gout.create_group(dname)
                    dout.create_dataset("actions", data=d["actions"][()])
                    for key in frames[0]:
                        dout.create_dataset(key, data=np.stack([f[key] for f in frames]))

                    # 一致性检查：原文件的 obs[t] 是执行动作 t 之后的状态，对应回放的 states[t+1]，所以错开一步比较
                    err = np.abs(dout["eef_pos"][()][1:] - d["obs/ee_pos"][()][:-1]).max()
                    max_err = max(max_err, err)
            scene.close()
            print(f"    {len(demos)} 条示教，末端位置与原记录的最大偏差 {max_err:.2e} 米")
            if max_err > 1e-3:
                print("    ⚠ 偏差超过 1 毫米：仿真环境可能和录制时的版本不一致，请先排查再使用这些数据")

    print(f"\n已保存到 {args.out}")


if __name__ == "__main__":
    main()