import numpy as np                                                          # 生成随机动作
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv  # 关键点观测版本的 Push-T 环境
from diffusion_policy.env.pusht.pusht_image_env import PushTImageEnv          # 图像观测版本的 Push-T 环境

for Env in (PushTKeypointsEnv, PushTImageEnv):                              # 两个版本都检查一遍
    env = Env()                                                             # 直接创建环境类，不经过 gym.make 的包装
    env.seed(0)                                                             # 固定随机种子
    obs = env.reset()                                                       # 重置，拿到初始观测
    shape = {k: v.shape for k, v in obs.items()} if isinstance(obs, dict) else obs.shape  # 观测可能是字典也可能是数组
    print(f"{Env.__name__} 初始观测：{shape}")                                # 打印观测的结构
    out = env.step(np.array([256.0, 256.0]))                                # 让智能体移向场地中心，执行一步
    print(f"  step 返回 {len(out)} 个值，奖励 {out[1]:.3f}")                   # 确认返回值个数（期望 4 个）
    env.close()                                                             # 关闭环境