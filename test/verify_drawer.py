import os                                                                 # 拼接路径
import imageio                                                            # 保存图片
from libero.libero import benchmark, get_libero_path                      # 任务集合和路径工具
from libero.libero.envs import OffScreenRenderEnv                         # 无窗口环境

suite = benchmark.get_benchmark_dict()["libero_goal"]()                   # LIBERO-Goal 任务组
task = suite.get_task(0)                                                  # 任务 0
bddl = os.path.join(get_libero_path("bddl_files"),                        # 场景描述文件路径
                    task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl,                             # 创建环境
                         camera_heights=128, camera_widths=128)
env.seed(0)                                                               # 固定随机种子
env.reset()                                                               # 重置
sim = env.env.sim                                                         # 底层仿真对象

joints = ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level",  # 三个抽屉关节
          "wooden_cabinet_1_bottom_level", "flat_stove_1_button"]         # 和炉灶旋钮关节
for j in joints:                                                          # 逐个关节
    jid = sim.model.joint_name2id(j)                                      # 关节名 → 关节编号
    print(f"{j}: 取值范围 {sim.model.jnt_range[jid]}")                     # 打印该关节允许的取值范围

def render(name):                                                         # 渲染当前画面并保存
    img = sim.render(camera_name="agentview", width=384, height=384)      # 从正面相机渲染一张图
    imageio.imwrite(f"{name}.png", img[::-1])                             # MuJoCo 渲染的图是上下颠倒的，翻转后保存

sites = ["wooden_cabinet_1_top_region", "wooden_cabinet_1_middle_region", # 要观察的三个抽屉区域标记点
         "wooden_cabinet_1_bottom_region"]
before = {s: sim.data.get_site_xpos(s).copy() for s in sites}             # 记录拉开前的位置
render("drawer_closed")                                                   # 保存拉开前的图

j = "wooden_cabinet_1_middle_level"                                       # 选中层抽屉
lo, hi = sim.model.jnt_range[sim.model.joint_name2id(j)]                  # 取它的取值范围
target = lo if abs(lo) > abs(hi) else hi                                  # 取绝对值更大的一端，即"完全拉开"的方向
sim.data.set_joint_qpos(j, target)                                        # 把关节直接设到完全拉开
sim.forward()                                                             # 重新计算所有刚体和标记点的位置
render("drawer_middle_open")                                              # 保存拉开后的图

print(f"\n中层抽屉设为 {target:.3f} 之后，各区域标记点的位移：")           # 下面打印位移
for s in sites:                                                           # 逐个标记点
    d = sim.data.get_site_xpos(s) - before[s]                             # 拉开后减拉开前
    print(f"  {s}: {d.round(3)}")                                         # 打印位移向量
env.close()                                                               # 关闭环境