import h5py                                                                     # 读取 hdf5
import numpy as np                                                              # 数值计算

raw = "data/LIBERO-datasets/libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5"  # 原始示教文件
ext = "data/cerebel/libero_goal_states.hdf5"                                    # 我们回放提取的文件
task = "open_the_middle_drawer_of_the_cabinet"                                  # 任务名

with h5py.File(raw, "r") as fr, h5py.File(ext, "r") as fe:                     # 同时打开两个文件
    d = fr["data/demo_0"]                                                       # 原始文件的第 0 条示教
    states = d["states"][()]                                                    # 完整仿真状态 [T, 79]
    q_states = states[:, 1:8]                                                   # 从状态里取出机械臂 7 个关节角（第 0 位是时间）
    q_obs = d["obs/joint_states"][()]                                           # 原文件记录的关节角 [T, 7]
    ee_obs = d["obs/ee_pos"][()]                                                # 原文件记录的末端位置 [T, 3]
    ee_rep = fe[f"{task}/demo_0/eef_pos"][()]                                   # 回放得到的末端位置 [T, 3]

print("【1】关节角：states 与 obs/joint_states 的最大差异")                         # 检查时间是否对齐
print(f"  同一时刻 t 对 t        ：{np.abs(q_states - q_obs).max():.2e}")         # 不错位时的差异
print(f"  obs 晚一步（t+1 对 t） ：{np.abs(q_states[1:] - q_obs[:-1]).max():.2e}")  # 假设 obs 比 states 早一步
print(f"  obs 早一步（t 对 t+1） ：{np.abs(q_states[:-1] - q_obs[1:]).max():.2e}")  # 假设 obs 比 states 晚一步

diff = ee_rep - ee_obs                                                          # 末端位置的逐帧偏差向量 [T, 3]
print("\n【2】末端位置：回放 − 原记录")                                              # 检查偏差的模式
print(f"  平均偏差向量 {diff.mean(0).round(4)}，标准差 {diff.std(0).round(4)}")     # 均值大、标准差小 → 恒定偏移
print(f"  错一步后的最大偏差：{np.abs(ee_rep[1:] - ee_obs[:-1]).max():.2e}，"
      f"{np.abs(ee_rep[:-1] - ee_obs[1:]).max():.2e}")                           # 如果错一步后偏差变小，说明是时间错位

speed = np.linalg.norm(np.diff(ee_obs, axis=0), axis=1)                         # 每一步末端移动的距离（速度的近似）
err = np.linalg.norm(diff[1:], axis=1)                                          # 每一步偏差的大小
print(f"\n【3】偏差大小与移动速度的相关系数：{np.corrcoef(speed, err)[0, 1]:.2f}")   # 接近 1 → 偏差随速度变化，指向时间错位