"""分层检查：核心模块不依赖仿真环境、训练数据和传输层（结构重构的约定，见 CLAUDE.md）。

    python tests/test_layering.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_layering.py

每个模块在一个新的 Python 进程里单独导入，再看 sys.modules 里多了哪些不该有的模块：
  cerebel.protocols、cerebel.control、cerebel.actions  只依赖 numpy / typing：连 torch 都不该载入
  cerebel.provenance  训练产物的来源信息，只用标准库（连 numpy 都不载入）
  cerebel.runtime、cerebel.upper、cerebel.obs  可以用 torch，但不能载入 LIBERO、robosuite、MuJoCo、h5py、rclpy，
                     也不能载入训练数据集模块（cerebel.data.*）和环境实现（cerebel.envs.*）；upper.eyes 同样
  cerebel.runtime  只有中间层和运行循环，不依赖上层 cerebel.upper
  cerebel.upper.scripted  写死的上层只依赖 protocols：不载入 torch
  cerebel.policies  不依赖任何数据模块（cerebel.data.*）和环境；归一化器是策略自己的（policies/normalizer.py）
  cerebel.envs.libero  导入包不载入 LIBERO（场景按需加载），整个环境包都不依赖训练数据 cerebel.data
  cerebel.data.libero_goal  从环境的对象表取任务常量，但不载入 LIBERO
  cerebel.evaluation 的 chains / metrics / contacts / failures  不载入 LIBERO，可以离线分析已有结果
  cerebel.evaluation.follow  位置扰动下的指标，只读 results.json：只用 numpy（不载入 torch、scipy、h5py、训练数据、环境）
  cerebel.evaluation.d5      E1 的判定与汇总（D5 四级判定、配对聚类自助法、S_irr）：同上，只用 numpy 与标准库
  cerebel.evaluation.place_labels  逐步记录的标签（拿着、脱手、掉落、放稳，二代 V2.1）：同上，只用 numpy 与标准库
  cerebel.evaluation.confirm_rules  放稳确认的三条规则，只收可观测量：同上，而且不载入标签模块和评分模块
  cerebel.evaluation.confirm_score / seal  放稳确认的评分与统计；测试半边的封存：同上，只用 numpy 与标准库
  cerebel.evaluation.confirm_online  规则乙的在线写法：同 confirm_rules，不载入标签模块和评分模块
  cerebel.evaluation.handoff_design / handoff_stats / handoff_extra  小闭环写死的数、统计和报表：只用 numpy 与标准库
  cerebel.evaluation.handoff / handoff_synth  小闭环的接线与合成核对：可以用 torch、中间层和写死的上层，不载入 LIBERO、训练数据
  cerebel.runtime.cards / skills  技能卡片和执行器：同 cerebel.runtime；cerebel.upper.phrases  口令和只说口令的上层：同 upper.scripted
  cerebel.evaluation.memory_design / memory_expect / memory_stats  教一次，留得住：只用 numpy 与标准库；推算停点的 memory_expect 不载入执行器、中间层和上层
  cerebel.evaluation.memory_run / memory_synth  同 handoff：不载入 LIBERO、训练数据；memory_run 导入时不载入执行器（脚本那一路不经过它）
  cerebel.evaluation.redirect_design / redirect_stats  提起碗后换去向：只用 numpy 与标准库；redirect / redirect_synth  同 handoff
  cerebel.runtime.pickwait  停住的中间层和照带空位的卡片做的执行器：同 cerebel.runtime；cerebel.upper.waiting  按时刻回话的脚本上层：同 upper.scripted
  cerebel.evaluation.pickwait_design / pickwait_stats / pickwait_report  拿起、停住、等我说放哪儿：只用 numpy 与标准库，离线推算不载入中间层和上层；pickwait / pickwait_synth  同 handoff
  cerebel.evaluation.cap_design / cap_stats  移位时给"保持朝向"的力气封顶：只用 numpy 与标准库，重算移位不载入移位器；cap / cap_synth  同 handoff
  cerebel.evaluation.retreat_design / retreat_stats / retreat_report  放完先抬手，再移位：只用 numpy 与标准库，离线重算不载入中间层和移位器；retreat / retreat_synth  同 handoff
  cerebel.evaluation.pause_design / pause_stats / pause_report  随时停、随时续：只用 numpy 与标准库，离线重算不载入中间层；pause / pause_synth  同 handoff
  cerebel.runtime.pause  停、继续、换、取消那一层：同 cerebel.runtime，也不载入评估；cerebel.evaluation.stopgo_design / stopgo_stats / stopgo_b_design / stopgo_b_stats / entry_design / entry_stats / entry_b_design / entry_b_script / entry_b_stats  只用 numpy 与标准库，比记录不载入中间层；stopgo / stopgo_synth / stopgo_fix_synth / stopgo_b / stopgo_b_synth / entry_flow / entry / entry_synth / entry_rig / entry_b / entry_b_synth / entry_b_quit / feel / feel_replay / feel_synth / align / align_replay / align_synth  同 handoff；feel_design / feel_stats / align_design / align_stats  只用 numpy 与标准库，比记录不载入中间层
  cerebel.evaluation.coast_design / coast_stats  顺着停（L）：只用 numpy 与标准库，离线核对不载入中间层；coast / coast_synth  同 handoff
  cerebel.evaluation.walk_design / walk_stats  边走边对（N）：只用 numpy 与标准库，离线核对不载入中间层（另拼五样的那个函数要用 torch，叫到才载入）；walk / walk_synth  同 handoff
  cerebel.evaluation.again_design / again_stats  半路又挪（P）：同 walk_design / walk_stats；again / again_synth  同 handoff
  cerebel.evaluation.late_design / late_stats  看得晚、看得抖（Q）：同 again_design / again_stats；late / late_synth  同 handoff
  cerebel.runtime.follow  边走边对，每一步重新量（R）：同 cerebel.runtime，不载入评估；evaluation.follow_flow  新入口开着时用的表和数：同 handoff
  cerebel.evaluation.inflow_design / inflow_stats  接进流程（R）：同 again_design / again_stats，后者另用 scipy；inflow / inflow_synth  同 handoff
  cerebel.runtime.leave  放完先退开（S）：同 cerebel.runtime，不载入评估；evaluation.leave_flow  四支的数和怎么装：同 handoff
  cerebel.evaluation.leave_design / leave_stats  放完先退开（S）：同 inflow_design / inflow_stats；leave / leave_synth  同 handoff
  cerebel.runtime.glance  看一眼肘（T）：同 cerebel.runtime，不载入评估；evaluation.elbow_flow  五支的数和怎么装：同 handoff；envs.libero.slack  肘的余量，包在场景外面：什么都不载入
  cerebel.evaluation.elbow_design / elbow_stats  看一眼肘（T）：同 leave_design / leave_stats；elbow / elbow_synth  同 handoff
  cerebel.upper.director  上层直接指挥（U）：传话那一层的子类，同 upper.scripted，只依赖 protocols 和 relay；evaluation.upper_flow  装配、出口、账：同 handoff，openai、cv2 用到才载入
  cerebel.evaluation.upper_plan / upper_stats  上层直接指挥（U）：同 elbow_design / elbow_stats；upper_run / upper_synth  同 handoff
  cerebel.evaluation.upper_fix_rules  补停、继续、取消（U 补）查规矩的那份：只看记录，什么都不载入；upper_fix_plan / upper_fix_stats  同 upper_plan / upper_stats；upper_fix_run / upper_fix_synth  同 handoff
  cerebel.perception  快感知的第一小块（V）：place 只用 numpy；look 可以用 torch、transformers；都不载入 LIBERO、MuJoCo、环境、训练数据、评估、中间层、上层
  cerebel.perception.still  脚印、相容、钟（W）：同 place，只用 numpy
  cerebel.evaluation.see_design / see_stats  照眼睛走（W）：同 plate_design / plate_stats；see / see_synth  同 handoff
  cerebel.perception.shape / shape_look  认整个形状（X）：同 place / look
  cerebel.evaluation.shape_design / shape_stats  认整个形状（X）：同 see_design / see_stats；shape_run / shape_synth  同 handoff
  cerebel.perception.pair / pair_look  碗也靠看（Y）：同 shape / shape_look；cerebel.evaluation.pair_design / pair_stats  同 shape_design / shape_stats；pair_run / pair_synth  同 handoff
  cerebel.evaluation.pair2_own  碗也靠看第二版（Y2）：只用标准库；pair2_design / pair2_stats  同 pair_design / pair_stats；pair2_run / pair2_synth  同 pair_run
  cerebel.envs.libero.camera  固定相机拍一张（V）：导入时不载入 LIBERO、MuJoCo，用到才载入
  cerebel.evaluation.plate_design / plate_stats  看图认盘子（V）：同 again_design / again_stats；plate / plate_synth  同 handoff
  cerebel.evaluation.rejoin_design / rejoin_stats  接回去（M）：只用 numpy 与标准库，离线核对不载入中间层（另拼五样的那个函数要用 torch，叫到才载入）；rejoin / rejoin_synth  同 handoff
  cerebel.evaluation.blur_design / blur_stats  看偏（K）：只用 numpy 与标准库，离线核对不载入中间层；blur / blur_synth  同 handoff
  cerebel.evaluation.adopt_design / adopt_stats  把"放完先抬手"写进流程的核对：只用 numpy 与标准库；pickwait_flow（现在采用的流程配置）/ adopt_synth / edge_synth / refuse_synth  同 handoff
  cerebel.envs.libero.substeps / steplog  子步接触记录器、逐步记录器：不载入 LIBERO、torch、训练数据
  cerebel.demogen.design / stats / labels / pause  示教生成的冻结设计、P1 统计、标签、P4b 的暂停式推进：只用 numpy；demogen.replay 导入时不载入 LIBERO
  cerebel.demogen.exposure / sampler  理论期望暴露、G3b 的抽签规则：只用 numpy；cerebel.data.demogen_mix 同 data.libero_goal；policies.schedule 不依赖数据
"""
import json
import subprocess
import sys

SIM = ("libero", "robosuite", "mujoco")
ENV_AND_DATA = SIM + ("h5py", "rclpy", "cerebel.data", "cerebel.envs")
RULES = {
    "cerebel.protocols": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.control": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.actions": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.provenance": ENV_AND_DATA + ("torch", "scipy", "numpy"),   # 来源信息只用标准库
    "cerebel.runtime": ENV_AND_DATA + ("cerebel.upper",),
    "cerebel.upper": ENV_AND_DATA + ("openai", "cv2"),   # openai、cv2 只在真正调用模型时才导入
    "cerebel.obs.libero_goal": ENV_AND_DATA,
    "cerebel.upper.eyes": ENV_AND_DATA,
    "cerebel.upper.scripted": ENV_AND_DATA + ("torch", "openai", "cv2"),
    "cerebel.policies.loading": ENV_AND_DATA,
    "cerebel.policies.normalizer": ENV_AND_DATA,
    # 环境包：导入它（如训练数据取任务常量）不载入 LIBERO（场景按需加载），也不依赖训练数据；场景本身可以载入 LIBERO
    "cerebel.envs.libero": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.envs.libero.scene": ("rclpy", "cerebel.data"),
    # 训练数据从环境的对象表取任务常量，但不能因此载入 LIBERO
    "cerebel.data.libero_goal": SIM + ("rclpy",),
    # 评估用的计划、指标、接触整理可以在没有 LIBERO 的地方分析已有结果
    "cerebel.evaluation.chains": SIM + ("rclpy",),
    "cerebel.evaluation.metrics": SIM + ("rclpy",),
    "cerebel.evaluation.contacts": SIM + ("rclpy",),
    "cerebel.evaluation.failures": SIM + ("rclpy",),
    "cerebel.evaluation.follow": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.d5": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.place_labels": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.confirm_rules": ENV_AND_DATA + ("torch", "scipy", "cerebel.evaluation.place_labels", "cerebel.evaluation.confirm_score"),   # 规则看不到评估端
    "cerebel.evaluation.confirm_score": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.seal": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.confirm_online": ENV_AND_DATA + ("torch", "scipy", "cerebel.evaluation.place_labels", "cerebel.evaluation.confirm_score"),   # 规则看不到评估端
    "cerebel.evaluation.handoff_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.evaluation.place_labels", "cerebel.evaluation.confirm_score"),
    "cerebel.evaluation.handoff_stats": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.handoff_extra": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.jam_stats": ENV_AND_DATA + ("torch", "scipy", "robosuite"),
    "cerebel.evaluation.handoff": SIM + ("h5py", "rclpy", "cerebel.data"),           # 小闭环的接线：场景由调用方给
    "cerebel.evaluation.handoff_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.runtime.cards": ENV_AND_DATA + ("cerebel.upper",),
    "cerebel.runtime.skills": ENV_AND_DATA + ("cerebel.upper",),
    "cerebel.upper.phrases": ENV_AND_DATA + ("torch", "openai", "cv2", "cerebel.runtime"),
    "cerebel.evaluation.memory_design": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.memory_expect": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 推算停点：看不到执行器
    "cerebel.evaluation.memory_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.memory_run": SIM + ("h5py", "rclpy", "cerebel.data", "cerebel.runtime.skills", "cerebel.runtime.cards", "cerebel.upper.phrases"),
    "cerebel.evaluation.memory_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.redirect_design": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.evaluation.redirect_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.redirect": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.redirect_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.runtime.pickwait": ENV_AND_DATA + ("cerebel.upper", "cerebel.evaluation"),
    "cerebel.upper.waiting": ENV_AND_DATA + ("torch", "openai", "cv2", "cerebel.runtime"),
    "cerebel.upper.relay": ENV_AND_DATA + ("torch", "openai", "cv2", "cerebel.runtime"),
    "cerebel.evaluation.pickwait_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.pickwait_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 离线推算：看不到中间层
    "cerebel.evaluation.pickwait_report": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.pickwait": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.pickwait_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.cap_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.cap_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 重算移位：看不到移位器
    "cerebel.evaluation.cap": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.cap_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.retreat_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.retreat_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 离线重算：看不到中间层和移位器
    "cerebel.evaluation.retreat_report": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.retreat": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.retreat_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.pause_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.pause_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 离线重算：看不到中间层
    "cerebel.evaluation.pause_report": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.pause": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.pause_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.runtime.pause": ENV_AND_DATA + ("cerebel.upper", "cerebel.evaluation"),
    "cerebel.evaluation.stopgo_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.stopgo_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 比记录：看不到中间层
    "cerebel.evaluation.stopgo": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.stopgo_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.stopgo_fix_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.stopgo_b_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.stopgo_b_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 照剧情另推：看不到中间层
    "cerebel.evaluation.stopgo_b": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.stopgo_b_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.entry_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 照剧情另推：看不到中间层
    "cerebel.evaluation.entry_flow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry_b_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.entry_b_script": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.entry_b_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),      # 比记录：看不到中间层，也看不到传话的
    "cerebel.evaluation.entry_rig": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry_b": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry_b_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.entry_b_quit": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.feel_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.feel_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.feel": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.feel_replay": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.feel_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.align_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.align_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.align": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.align_replay": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.align_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.blur_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.blur_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.blur": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.blur_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.coast_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.coast_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.coast": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.coast_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.walk_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.walk_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.walk": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.walk_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.again_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.again_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.again": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.again_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.late_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.late_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.late": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.late_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.runtime.follow": ENV_AND_DATA + ("cerebel.upper", "cerebel.evaluation"),
    "cerebel.evaluation.follow_flow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.inflow_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.inflow_stats": ENV_AND_DATA + ("torch", "cerebel.runtime", "cerebel.upper"),      # 停住、移位的命令要逐位相同，转动用 scipy；看不到中间层
    "cerebel.evaluation.inflow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.inflow_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.runtime.leave": ENV_AND_DATA + ("cerebel.upper", "cerebel.evaluation"),
    "cerebel.evaluation.leave_flow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.leave_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.leave_stats": ENV_AND_DATA + ("torch", "cerebel.runtime", "cerebel.upper"),      # 命令要逐位相同，转动用 scipy；看不到中间层
    "cerebel.evaluation.leave": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.leave_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.runtime.glance": ENV_AND_DATA + ("cerebel.upper", "cerebel.evaluation"),
    "cerebel.envs.libero.slack": SIM + ("torch", "scipy", "h5py", "rclpy", "cerebel.data", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.evaluation.elbow_flow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.elbow_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.elbow_stats": ENV_AND_DATA + ("torch", "cerebel.runtime", "cerebel.upper"),      # 命令要逐位相同，转动用 scipy；看不到中间层
    "cerebel.evaluation.elbow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.elbow_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.upper.director": ENV_AND_DATA + ("torch", "scipy", "openai", "cv2", "cerebel.runtime", "cerebel.evaluation"),
    "cerebel.evaluation.upper_flow": SIM + ("h5py", "rclpy", "cerebel.data", "openai", "cv2"),
    "cerebel.evaluation.upper_plan": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.upper_stats": ENV_AND_DATA + ("torch", "cerebel.runtime", "cerebel.upper"),      # 命令要逐位相同，转动用 scipy；看不到上层、中间层
    "cerebel.evaluation.upper_run": SIM + ("h5py", "rclpy", "cerebel.data", "openai", "cv2"),
    "cerebel.evaluation.upper_synth": SIM + ("h5py", "rclpy", "cerebel.data", "openai", "cv2"),
    "cerebel.evaluation.upper_fix_rules": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.upper_fix_plan": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.upper_fix_stats": ENV_AND_DATA + ("torch", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.upper_fix_run": SIM + ("h5py", "rclpy", "cerebel.data", "openai", "cv2"),
    "cerebel.evaluation.upper_fix_synth": SIM + ("h5py", "rclpy", "cerebel.data", "openai", "cv2"),
    "cerebel.perception": ENV_AND_DATA + ("torch", "transformers", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.perception.place": ENV_AND_DATA + ("torch", "transformers", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.perception.still": ENV_AND_DATA + ("torch", "transformers", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.perception.shape": ENV_AND_DATA + ("torch", "transformers", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.perception.pair": ENV_AND_DATA + ("torch", "transformers", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.perception.pair_look": ENV_AND_DATA + ("torch", "transformers", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.perception.shape_look": ENV_AND_DATA + ("torch", "transformers", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),      # 导入时还不载入，跑起来才用
    "cerebel.perception.look": ENV_AND_DATA + ("cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),      # 看图的：可以用 torch、transformers
    "cerebel.envs.libero.camera": SIM + ("torch", "scipy", "h5py", "rclpy", "cerebel.data", "cerebel.runtime", "cerebel.upper", "cerebel.evaluation"),
    "cerebel.evaluation.plate_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.plate_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.perception"),      # 看不到眼睛
    "cerebel.evaluation.plate": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.see_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.see_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.perception"),      # 看不到眼睛和接线
    "cerebel.evaluation.see": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.see_synth": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.shape_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.shape_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.perception"),      # 看不到眼睛和接线
    "cerebel.evaluation.pair_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.pair_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.perception"),
    "cerebel.evaluation.pair_run": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.pair_synth": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.pair2_own": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper", "cerebel.perception"),
    "cerebel.evaluation.pair2_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.pair2_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper", "cerebel.perception"),
    "cerebel.evaluation.pair2_run": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.pair2_synth": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.shape_run": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.shape_synth": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.plate_synth": SIM + ("h5py", "rclpy", "cerebel.data", "transformers"),
    "cerebel.evaluation.rejoin_design": ENV_AND_DATA + ("torch", "scipy", "numpy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.rejoin_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.rejoin": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.rejoin_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.pickwait_flow": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.adopt_design": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.adopt_stats": ENV_AND_DATA + ("torch", "scipy", "cerebel.runtime", "cerebel.upper"),
    "cerebel.evaluation.adopt_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.edge_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.refuse_synth": SIM + ("h5py", "rclpy", "cerebel.data"),
    "cerebel.evaluation.batch": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),
    # 子步记录器只读 sim.data（由场景传入），自己不载入 LIBERO；示教生成的设计与统计只用 numpy
    "cerebel.envs.libero.substeps": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),
    "cerebel.envs.libero.steplog": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),
    "cerebel.envs.libero.armlog": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),
    "cerebel.demogen.design": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.demogen.stats": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.demogen.labels": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.demogen.pause": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.demogen.fidelity": SIM + ("h5py", "rclpy", "cerebel.data", "torch", "scipy"),
    "cerebel.demogen.replay": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),   # 重放器只在构造时载入 LIBERO
    "cerebel.demogen.fixaug": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),   # 设施增强的核心：用场景时才载入 LIBERO
    "cerebel.demogen.objaug": SIM + ("h5py", "rclpy", "cerebel.data", "torch"),   # 物体增强的核心：collect_sources 用到时才载入 LIBERO、h5py、数据
    "cerebel.demogen.exposure": ENV_AND_DATA + ("torch", "scipy"),               # 理论采样的期望暴露：只用 numpy
    "cerebel.demogen.sampler": ENV_AND_DATA + ("torch", "scipy"),                # G3b 的抽签规则与样本键：只用 numpy
    "cerebel.data.demogen_mix": SIM + ("rclpy",),                                # G3b 新采样路径的训练数据：同 data.libero_goal，不载入 LIBERO
    "cerebel.policies.schedule": ENV_AND_DATA,                                   # 学习率调度：可以用 torch，不依赖数据与环境
}


def loaded_after_import(module):
    """在新进程里导入 module，返回之后 sys.modules 里的全部模块名。"""
    code = f"import sys, json, {module}; print(json.dumps(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_layering():
    for module, forbidden in RULES.items():
        mods = loaded_after_import(module)
        bad = sorted({m for m in mods for f in forbidden if m == f or m.startswith(f + ".")})
        assert not bad, f"导入 {module} 时载入了不该依赖的模块：{bad}"


if __name__ == "__main__":
    test_layering()
    print("分层检查通过：" + "；".join(f"{m} 不载入 {'、'.join(f)}" for m, f in RULES.items()))
