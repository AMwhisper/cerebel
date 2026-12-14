"""检查环境给出的关键点，和 zarr 数据集里的关键点是否是同一套定义。

思路：数据集里每一帧都存了完整状态 state = (agent_x, agent_y, block_x, block_y, block_angle)。
把环境设置到这个状态，读出它计算的 9 个关键点，应该和数据集记录的 keypoint 完全一致。
如果不一致，训练时看到的关键点和评估时看到的就不是一回事，评估结果没有意义。

用法（在 ~/cerebel 下）：
    PYTHONPATH=third_party/diffusion_policy python test/check_pusht_keypoints.py "$ZARR"
"""
import sys                                                                    # 读取命令行参数
import numpy as np                                                            # 数值计算
import zarr                                                                   # 读取 zarr 数据集
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv  # 关键点版本的官方环境

root = zarr.open(sys.argv[1], mode="r")                                       # 打开数据集
state = root["data/state"][:]                                                 # 每帧完整状态 [N, 5]
kp_data = root["data/keypoint"][:]                                            # 数据集记录的关键点 [N, 9, 2]
idx = np.linspace(0, len(state) - 1, 20).astype(int)                          # 均匀抽查 20 帧

for legacy in (False, True):                                                  # legacy 只影响"按状态摆放 T 块"的顺序，两种都试
    kp_err, agent_err = [], []                                                # 记录两种误差
    for i in idx:                                                             # 逐帧检查
        env = PushTKeypointsEnv(legacy=legacy, reset_to_state=state[i])       # 让环境重置到数据集的这一帧
        o = env.reset()                                                       # 取出环境计算的观测（40 维）
        kp_err.append(np.abs(o[:18].reshape(9, 2) - kp_data[i]).max())        # 前 18 维 = 9 个关键点
        agent_err.append(np.abs(o[18:20] - state[i, :2]).max())               # 接下来 2 维 = 智能体位置
        env.close()                                                           # 关闭环境
    print(f"legacy={legacy}：关键点最大误差 {max(kp_err):.4f} 像素，"
          f"智能体位置最大误差 {max(agent_err):.4f} 像素")                    # 两个误差都应接近 0
