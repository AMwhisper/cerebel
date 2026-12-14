import numpy as np                                                            # 数值计算
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv  # 关键点版本的官方环境

rewards = []                                                                  # 每个回合的初始重合度
for ep in range(20):                                                          # 和评估用同样的 20 个测试回合
    env = PushTKeypointsEnv()                                                 # 创建环境
    env.seed(100000 + ep)                                                     # 和 train_pusht.py 的评估种子完全一致
    o = env.reset()                                                           # 重置，拿到初始观测
    _, r, _, _ = env.step(o[18:20])                                           # 让智能体移到它自己所在的位置，即原地不动
    rewards.append(r)                                                         # 记录此时的奖励（初始重合度）
    env.close()                                                               # 关闭环境
print(f"原地不动的平均得分：{np.mean(rewards):.3f}，各回合：{np.round(rewards, 2)}")  # 这就是"什么都不做"的基线