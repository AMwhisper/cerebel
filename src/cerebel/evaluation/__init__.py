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
    confirm_online.py 规则乙的在线写法 RuleBOnline：只收目标名字、State 里两个位置、本步下发的夹爪命令
    handoff_design.py 小闭环"放碗后换指令"写死的数（链、支、种子、批次、门槛，设计见 docs/gen2/handoff.md）
    handoff.py      小闭环的接线：分两段的中间层 StageMiddle、整链逐步记录 ChainLog、run_chain（直接用 cerebel.runtime 的循环）
    handoff_stats.py 小闭环的逐位比较、每回合的机制计数、整簇重抽与整簇符号翻转、各张报表
    handoff_extra.py 小闭环在基线批之后补的报表和核对（只作诊断）：失败分类、移位没到位、同一时点几何；同一步交接、噪声诊断前缀、起点
    jam_stats.py    移位卡住的诊断：清单、肘部几何、接触归类、与正式批的核对、时序与末段、各张表（设计见 docs/gen2/reposition_jam.md）
    handoff_synth.py 小闭环的合成核对：在线的三个判断与离线首报逐回合相同
    batch.py        2026-12-26 之后的二代新入口共用的跑批：核提交、分进程、续跑、写完才改名、载入登记的模型
    memory_design.py / memory_expect.py / memory_run.py / memory_stats.py / memory_synth.py
                    教一次，留得住：写死的数与清单、独立推算停点（不导入执行器）、一个回合的接线、评分与逐位比较、第一关的合成检查（设计见 docs/gen2/skill_memory.md）
    redirect_design.py / redirect.py / redirect_stats.py / redirect_synth.py
                    提起碗后换去向：写死的数与清单、触发 / 手写保持 / 换句的子类和逐步记录、离线评分与统计、合成边界例子（设计见 docs/gen2/redirect.md）
评估层可以依赖训练数据和环境的对象表；中间层和上层不依赖它。
"""
