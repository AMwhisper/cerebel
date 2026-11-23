import os                                                            # 拼接路径
from libero.libero import benchmark, get_libero_path                 # 任务集合和路径工具
from libero.libero.envs import OffScreenRenderEnv                    # 无窗口环境

suite = benchmark.get_benchmark_dict()["libero_goal"]()              # LIBERO-Goal 任务组
task = suite.get_task(0)                                             # 任务 0：打开中间抽屉
bddl = os.path.join(get_libero_path("bddl_files"),                   # 场景描述文件路径
                    task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl,                        # 创建环境
                         camera_heights=128, camera_widths=128)
env.seed(0)                                                          # 固定随机种子
env.reset()                                                          # 重置，完成场景初始化
sim = env.env.sim                                                    # 取出底层的 MuJoCo 仿真对象
fixtures = ["wooden_cabinet_1", "flat_stove_1", "wine_rack_1"]       # 要检查的三个设施

for fx in fixtures:                                                  # 逐个设施检查
    print(f"\n===== {fx} =====")                                     # 打印分隔标题
    bodies = [b for b in sim.model.body_names if b and fx in b]      # 名字里包含设施名的刚体
    for b in bodies:                                                 # 逐个刚体
        print(f"  刚体 {b}: 位置 {sim.data.get_body_xpos(b).round(3)}")  # 打印刚体在世界坐标系中的位置
    joints = [j for j in sim.model.joint_names if j and fx in j]     # 名字里包含设施名的关节
    for j in joints:                                                 # 逐个关节
        print(f"  关节 {j}: 当前值 {sim.data.get_joint_qpos(j)}")     # 打印关节当前的位置值（滑动距离或转角）
    sites = [s for s in sim.model.site_names if s and fx in s]       # 名字里包含设施名的标记点
    for s in sites:                                                  # 逐个标记点
        print(f"  标记点 {s}: 位置 {sim.data.get_site_xpos(s).round(3)}")  # 打印标记点位置

env.close()                                                          # 关闭环境