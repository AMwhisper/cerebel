"""评估：任务链的定义与逐回合对照、诊断用的观测变换、评估指标、接触记录的整理（2026-12 由运行脚本移来）。

    chains.py       CHAINS（任务 3、C1~C4）、RESTORE、episode_key、stage_stats、intervened
    diagnostics.py  诊断用的观测变换（--zero_knob、--reset_unmoved、--reset_unmoved_objects）及其数据规则
    metrics.py      按状态的成功（HIGH_Z、STATE_CHECKS）、上层宣布完成的分类、推翻中间层信号的统计
    contacts.py     接触记录的整理（第一次接触、部件）、早接触的门槛 EARLY
评估层可以依赖训练数据和环境的对象表；中间层和上层不依赖它。
"""
