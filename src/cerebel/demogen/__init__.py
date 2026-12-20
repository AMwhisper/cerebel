"""示教生成 v2（设计见 CLAUDE.md"示教生成 v2"）。

    design.py   冻结的设计：事件、过渡窗口、偏移轨迹（只用 numpy）
    stats.py    P1 的统计：β、逐轴回归、生成后的理论预测、ICC（只用 numpy）
    sources.py  来源示教：#1、#7、#2 的训练示教与来源资格（P3）
    labels.py   命令与两种标签：偏移后的绝对模式命令、增量标签的反算与正向重建、分级（只用 numpy）
    fidelity.py P2.5 零偏移重放的忠实度对照：五类穿透、严格接触违规与持续时间、目标误差、自由空间的 α、忠实度 F（只用 numpy）
    replay.py   闭环重放与筛选（P2、P4）：挪动有效性、绝对模式重放、手指穿透、接触规则、抓取稳定性（Replayer 要 LIBERO）
"""
