import os                                                                       # 拼接路径
import h5py                                                                     # 读取 hdf5
import numpy as np                                                              # 数值计算
from libero.libero import benchmark, get_libero_path                            # 任务集合和路径工具
from libero.libero.envs import OffScreenRenderEnv                               # 无窗口环境

suite = benchmark.get_benchmark_dict()["libero_goal"]()                         # LIBERO-Goal 任务组
task = suite.get_task(0)                                                        # 任务 0
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)  # 场景描述文件
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)     # 创建环境
env.seed(0)                                                                     # 固定随机种子
env.reset()                                                                     # 重置

raw = f"data/LIBERO-datasets/libero_goal/{task.name}_demo.hdf5"                 # 原始示教文件
with h5py.File(raw, "r") as f:                                                  # 打开文件
    states = f["data/demo_0/states"][()]                                        # 完整仿真状态 [T, 79]
    actions = f["data/demo_0/actions"][()]                                      # 示教动作 [T, 7]

errs_next, errs_same = [], []                                                   # 分别记录和 t+1、和 t 比较的误差
for t in range(0, len(actions) - 1, 10):                                        # 每隔 10 步抽查一次
    env.set_init_state(states[t])                                               # 把仿真设置到 states[t]
    env.step(actions[t])                                                        # 真正执行一步动作 actions[t]
    q_now = env.env.sim.data.qpos[:7].copy()                                    # 执行后机械臂的 7 个关节角
    errs_next.append(np.abs(q_now - states[t + 1, 1:8]).max())                  # 与 states[t+1] 的关节角比较
    errs_same.append(np.abs(q_now - states[t, 1:8]).max())                      # 与 states[t] 的关节角比较（对照）
env.close()                                                                     # 关闭环境

print(f"执行 actions[t] 后，与 states[t+1] 的最大差异：{max(errs_next):.2e}")      # 如果很小，说明 states[t] 是动作 t 之前的状态
print(f"对照：与 states[t] 的最大差异：           {max(errs_same):.2e}")          # 应该明显更大