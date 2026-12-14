"""回放 LIBERO-Goal 原始示教，提取中间层需要的全部状态。

原始 hdf5 里只有图像和机器人自身状态，没有物体和设施的位姿。
但每一步都存了完整的仿真状态 states（79 维），把它设回仿真，就能读出任何想要的量。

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
import os
from pathlib import Path

import h5py
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

# 场景里的名字都来自之前的探索脚本
OBJECTS = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]
SITES = [
    "wooden_cabinet_1_top_side",        # 柜子顶部
    "wooden_cabinet_1_top_region",      # 上层抽屉内部（随抽屉移动）
    "wooden_cabinet_1_middle_region",   # 中层抽屉内部（随抽屉移动）
    "wooden_cabinet_1_bottom_region",   # 下层抽屉内部（随抽屉移动）
    "flat_stove_1_cook_region",         # 炉灶加热区
    "flat_stove_1_default_site",        # 炉灶本体（旋钮附近）
    "wine_rack_1_top_region",           # 酒架
]
JOINTS = [
    "wooden_cabinet_1_top_level",       # 上层抽屉，范围 [-0.16, 0.01]，负值为拉开
    "wooden_cabinet_1_middle_level",    # 中层抽屉
    "wooden_cabinet_1_bottom_level",    # 下层抽屉
    "flat_stove_1_button",              # 炉灶旋钮，范围 [-0.005, 2.1] 弧度
]


def make_env(task):
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
    env.seed(0)
    env.reset()
    return env


def set_state(env, state):
    """把一帧完整的仿真状态设回环境，返回此时的观测字典。"""
    if hasattr(env, "set_init_state"):
        return env.set_init_state(state)              # LIBERO 自带的接口：设置状态并重新生成观测
    sim = env.env.sim                                 # 退路：直接操作底层仿真
    sim.set_state_from_flattened(state)
    sim.forward()
    return env.env._get_observations(force_update=True)


def read_frame(env, obs):
    """从当前仿真状态里读出中间层需要的全部量。"""
    sim = env.env.sim
    return {
        "obj_pos": np.stack([obs[f"{o}_pos"] for o in OBJECTS]),
        "obj_quat": np.stack([obs[f"{o}_quat"] for o in OBJECTS]),
        "site_pos": np.stack([sim.data.get_site_xpos(s).copy() for s in SITES]),
        "fixture_qpos": np.array([float(sim.data.get_joint_qpos(j)) for j in JOINTS]),
        "eef_pos": obs["robot0_eef_pos"].copy(),
        "eef_quat": obs["robot0_eef_quat"].copy(),
        "gripper_qpos": obs["robot0_gripper_qpos"].copy(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/LIBERO-datasets/libero_goal")
    parser.add_argument("--out", default="data/cerebel/libero_goal_states.hdf5")
    parser.add_argument("--tasks", type=int, nargs="*", default=None)
    parser.add_argument("--max_demos", type=int, default=None)
    args = parser.parse_args()

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_ids = args.tasks if args.tasks else list(range(suite.n_tasks))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.out, "a") as fout:            # "a"：追加模式，可以分几次处理不同任务
        for tid in task_ids:
            task = suite.get_task(tid)
            src = Path(args.data_dir) / f"{task.name}_demo.hdf5"
            print(f"\n[{tid}] {task.language}\n    读取 {src.name}")
            if task.name in fout:
                del fout[task.name]                   # 重新处理时覆盖旧结果
            gout = fout.create_group(task.name)
            gout.attrs["language"] = task.language
            gout.attrs["task_id"] = tid

            env = make_env(task)
            max_err = 0.0
            with h5py.File(src, "r") as fin:
                demos = sorted(fin["data"].keys(), key=lambda s: int(s.split("_")[1]))
                if args.max_demos:
                    demos = demos[: args.max_demos]
                for dname in demos:
                    d = fin["data"][dname]
                    states = d["states"][()]
                    frames = [read_frame(env, set_state(env, s)) for s in states]

                    dout = gout.create_group(dname)
                    dout.create_dataset("actions", data=d["actions"][()])
                    for key in frames[0]:
                        dout.create_dataset(key, data=np.stack([f[key] for f in frames]))

                    # 一致性检查：原文件的 obs[t] 是执行动作 t 之后的状态，对应回放的 states[t+1]，所以错开一步比较
                    err = np.abs(dout["eef_pos"][()][1:] - d["obs/ee_pos"][()][:-1]).max()
                    max_err = max(max_err, err)
            env.close()
            print(f"    {len(demos)} 条示教，末端位置与原记录的最大偏差 {max_err:.2e} 米")
            if max_err > 1e-3:
                print("    ⚠ 偏差超过 1 毫米：仿真环境可能和录制时的版本不一致，请先排查再使用这些数据")

    print(f"\n已保存到 {args.out}")


if __name__ == "__main__":
    main()