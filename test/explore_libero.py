import os                                                       # 用于拼接文件路径
from libero.libero import benchmark, get_libero_path            # LIBERO 的任务集合和路径工具
from libero.libero.envs import OffScreenRenderEnv               # 无窗口渲染的环境类

suite = benchmark.get_benchmark_dict()["libero_goal"]()         # 取出 LIBERO-Goal 任务组
for i in range(suite.n_tasks):                                  # 遍历这一组里的每个任务
    print(i, suite.get_task(i).language)                        # 打印任务编号和语言指令

task = suite.get_task(0)                                        # 取第 0 个任务来检查观测
bddl = os.path.join(get_libero_path("bddl_files"),              # 拼出描述该任务场景的 BDDL 文件路径
                    task.problem_folder, task.bddl_file)
# env = OffScreenRenderEnv(bddl_file_name=bddl,                   # 用 BDDL 文件创建环境
#                          camera_heights=128, camera_widths=128) # 图像分辨率设小一点，加快速度
# env.seed(0)                                                     # 固定随机种子
# obs = env.reset()                                               # 重置环境，拿到第一帧观测

# print("\n观测字段：")                                            # 下面逐个打印观测里的字段
# for k, v in obs.items():                                        # 遍历观测字典
#     print(f"  {k}: {getattr(v, 'shape', v)}")                   # 打印字段名和形状
# env.close()                                                     # 关闭环境，释放资源
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)  # 和之前一样创建环境
env.reset()                                                                            # 重置一次，让场景完成初始化
inner = env.env                                                                        # 取出里面真正的 robosuite 环境对象
print("可移动物体：", list(getattr(inner, "objects_dict", {}).keys()))                   # LIBERO 记录可移动物体的字典
print("固定设施：", list(getattr(inner, "fixtures_dict", {}).keys()))                    # LIBERO 记录固定设施的字典
env.close()                                                                            # 关闭环境