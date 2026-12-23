# Cerebel 文档索引

先看[当前进度](current.md)或[工程手册](../CLAUDE.md)。下面按旧版 `CLAUDE.md`（`21654d0`）顺序排列，行号只指迁移时的原文。旧注释里提到的小节名仍可检索。历史记录中的“待做”“停下”以当时阶段为准。

| 旧行号 | 去哪里读 | 原节名与检索词 |
|---|---|---|
| 1–30 | [项目定位与设计原则](../CLAUDE.md) | 见左栏 |
| 31–79 | [环境、依赖锁定与重建](environment.md) | 见左栏 |
| 80–193 | [目录结构与脚本用途](layout.md) | 见左栏 |
| 194–282 | [分层与接口、坐标系、动作语义](architecture.md) | 见左栏 |
| 283–315 | [重构核对工具与复现实验](verification.md) | 见左栏 |
| 316–407 | [数据流水线、LIBERO 事实、设施摆放](data.md) | 关于 LIBERO 数据的已验证事实、场景、实时场景与完成判断 |
| 408–482 | [72 维观测、任务切分、CLIP 与 token 接口](observations.md) | 72 维观测布局、指令与任务切分、指令编码 |
| 483–580 | [训练、对照模型与备份、来源信息、测试](training.md) | 测试结果 |
| 581–668 | [环境评估、基线、位置扰动指标](eval.md) | 基线结果、位置扰动下的指标 |
| 669–755 | [运行时、事件接口与停滞检测](runtime.md) | 运行时与任务链 |
| 756–953 | [任务链评估、技能串联 3a、相关性的粒度](experiments/chain.md) | 任务链评估结果、第 2 步结论 |
| 954–1030 | [设施反事实增强 A′ 与评估](experiments/fixtures.md) | 反事实数据增强、A′ 评估结果 |
| 1031–1208 | [C3 第二步、种子对照、轨迹与失败归类](experiments/c3.md) | C3 第二步：A′ 与种子实验 |
| 1209–1355 | [物体状态增强、回归与留一法](experiments/objects.md) | 见左栏 |
| 1356–1466 | [诊断、实验 3 和 3b](experiments/diagnostics.md) | 诊断：#6 的参照与感知噪声、实验 3：中间层是否用观测到的被操作物体位置、实验 3b：示教范围内只改观测 |
| 1467–1545 | [EefTarget 第 1 步与动作对照](experiments/eeftarget.md) | EefTarget 第 1 步：只换动作表示 |
| 1546–1743 | [实验 3c、目标跟随增益与 G 的有效性检验](experiments/follow.md) | 实验 3c：目标跟随增益、G 的有效性检验：names 种子 0 对种子 1 |
| 1744–1833 | [上层规划、交互模式、任务完成裁决](upper.md) | 见左栏 |
| 1834–1953 | [上层结果、脚本对照与提示词](experiments/upper.md) | 见左栏 |
| 1954–1979 | [Push-T 基线（遗留）](pusht.md) | 见左栏 |
| 1980–2016 | [验证原则、统计规则、mini_dp 经验与代码约定](../CLAUDE.md) | 来自 mini_dp 的经验 |
| 2017–2135 | [历史进度清单与候选实验（已归档，最新状态见 current.md）](progress_history.md) | 当前进度与下一步、待做的实验 |
| 2136–2185 | [主实验、采样器和归一化器](demogen/plan.md) | 示教生成阶段的计划 |
| 2186–2298 | [示教生成 v2 冻结设计、其他决定、D5 与 G_rel](demogen/design.md) | 冻结的设计 |
| 2299–2317 | [P0 落稳与子步记录](demogen/p0.md) | P0 落稳修复与子步记录器 |
| 2318–2354 | [P1 独立复算](demogen/p1.md) | 见左栏 |
| 2355–2394 | [P3 来源与过渡窗口](demogen/p3.md) | 见左栏 |
| 2395–2457 | [P2 零偏移闭环重放](demogen/p2.md) | 见左栏 |
| 2458–2555 | [P2.5 忠实度对照、来源覆盖与有效来源数](demogen/p25.md) | P2.5 零偏移重放的忠实度对照 |
| 2556–2644 | [P2.6 失真定位](demogen/p26.md) | P2.6 零偏移重放失真的定位 |
| 2645–2752 | [P2.6 第二轮动力学诊断](demogen/p26-dynamics.md) | P2.6 第二轮：动力学诊断 |
| 2753–2933 | [P2.6 最后一轮 D+G 与出口判据](demogen/p26-final.md) | P2.6 最后一轮：截段重放、热启动、D+G |
| 2934–3130 | [P4 有限规模试生成与审阅](demogen/p4.md) | P4：有限规模试生成、P4 的审阅 |
| 3131–3312 | [P4b 暂停式推进与审阅](demogen/p4b.md) | P4b：暂停式推进的补救重放、P4b 的审阅 |
| 3313–3614 | [G1 请求、两次判据修订、冻结结果与审阅](demogen/g1.md) | G1：全量生成 |
| 3615–3654 | [G2 第 0 步手掌与手臂接触审计](demogen/g2.md) | 见左栏 |
| （新） | [G3 量程、期望暴露与采样器](demogen/g3.md) | G3a 量程与期望暴露审计；G3b 采样器实现与验证、G3b 的审阅 |
| （新） | [T 正式训练](demogen/t.md) | T 正式训练的设计、T 的结果（含断电与恢复）、T 的审阅 |
| （新） | [评估 E0、E1](demogen/eval.md) | E1 正式评估的设计、E0 的计划（管线验证）、E0 的结果、E0 的审阅、E1 的执行计划与分析口径、E1 的结果 |

## 找回旧引用

- [分层与接口、EefTarget、test_layering](architecture.md) · [按锁文件重建环境](environment.md) · [来源信息](training.md)
- [72 维观测布局](observations.md) · [位置扰动下的指标](eval.md) · [上层（大模型）与按状态的成功](upper.md)
- [移位、没动过的关节换成训练值](experiments/chain.md) · [开环重放累积误差](experiments/fixtures.md) · [C3 第二步](experiments/c3.md) · [实验 3c、G_cmd、test_follow](experiments/follow.md)
- [示教生成 v2、D5 修订](demogen/design.md) · [P2.6 最后一轮](demogen/p26-final.md) · [P4 第三节](demogen/p4.md) · [P4b](demogen/p4b.md)
- [G1 停下点的审阅、G1 续跑离桌前分叉的审阅、G1 的审阅（含 G2 预测）](demogen/g1.md) · [G2 第 0 步](demogen/g2.md)

在仓库根目录按短语检索。例如 `rg -n '没动过的关节换成训练值|第 2 步结论' docs/`。若旧脚本只写了“见 CLAUDE.md”，先按脚本名或概念查上表。实验阶段使用项目原有编号，P3 在 P2 之前完成。

后续每个新阶段只维护一份专题，追加预登记、结果和复审，更新 [current.md](current.md) 与本页导航。不要把报告全文复制到入口。已有专题保留原文及其时间顺序，新增更正注明日期与依据。
