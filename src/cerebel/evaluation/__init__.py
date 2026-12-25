"""评估：任务链的定义与逐回合对照、诊断用的观测变换、评估指标、接触记录的整理（2026-12 由运行脚本移来）。

    chains.py       CHAINS（任务 3、C1~C4）、RESTORE、episode_key、stage_stats、intervened
    diagnostics.py  诊断用的观测变换（--zero_knob、--reset_unmoved、--reset_unmoved_objects）及其数据规则
    metrics.py      按状态的成功（HIGH_Z、STATE_CHECKS）、上层宣布完成的分类、推翻中间层信号的统计
    contacts.py     接触记录的整理（第一次接触、部件）、早接触的门槛 EARLY
    failures.py     C3 第二步的逐回合统计与失败分类（c3_world、traj_classify 共用）
    follow.py       位置扰动下的指标：保持率（R_rel、R_paired、S_pert）、位置响应（G、S、E_follow、e_⊥）、配对检验与配对聚类自助法；
                    实验 3c 的报告（python -m cerebel.evaluation.follow exp3c）
    place_labels.py 逐步记录（eval_libero.py --record_steps）的标签：拿着、脱手、掉落、放稳（二代 V2.1，只用 numpy）
    confirm_rules.py 放稳确认的三条规则（规则乙、几何首次 + 20 步、规则甲）：只收可观测量 Observables
    confirm_score.py 放稳确认的两个查谓词的对照（特权量）、稳定区间评分、配对差与区间（判据见 docs/gen2/confirm_freeze.md）
    seal.py         测试半边（起点 25～49）的封存：读逐步记录的唯一入口 load_record，打开的条件 open_test_half
评估层可以依赖训练数据和环境的对象表；中间层和上层不依赖它。
"""
