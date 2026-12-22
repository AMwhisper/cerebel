"""位置扰动下的指标：保持率与位置响应（实验 3c 的分析，从临时脚本整理进包里）。只读 eval_libero.py 的 results.json，只用 numpy。

    python -m cerebel.evaluation.follow                         # 自检（合成数据，不读文件）
    python -m cerebel.evaluation.follow exp3c [--root runs/libero]   # 实验 3c 的报告（与原先的分析脚本逐项相同）+ 新指标
    python -m cerebel.evaluation.follow pair <基线 results.json> <扰动 results.json> [--index K]
        [--ref <0.5 毫米参照 results.json>] [--repeat <再跑一次的基线 results.json>]   # 一个模型、一条指令的全部指标

定义见 CLAUDE.md"位置扰动下的指标"。两次运行按回合种子逐回合配对（eval_libero.py 的回合种子 = --seed + 1000 × 指令编号 + 回合号）；
扰动回合里只有有效回合（--displace real 会去掉无效回合），基线必须包含它们的种子。
保持率（N = 有效配对回合数，N_b / N_p = 基线 / 扰动成功数，N_11 = 两边都成功）：
  R_rel = N_p / N_b，R_paired = N_11 / N_b，S_pert = N_p / N；另给 McNemar 精确检验与按初始状态的聚类符号翻转检验。
位置响应（需要 --record_events；事件 = 第一次下"闭合夹爪"命令的那一步，按事件对齐；只取水平分量 x, y）：
  δp_o     被扰动物体的观测偏移（扰动回合 displace 里记录的 offset：--displace obs / real 是完整精度；
           obs_demo 按 0.01 毫米舍入过，2~3 厘米时相对误差 < 0.04%）
  G_cmd    = δp_cmdᵀδp_o / |δp_o|²，δp_cmd = 两回合事件时刻控制器 set_goal 之后的目标位置 goal_pos 之差。
           扰动的是被操作物体（= 事件记录里的 object）时就是 G_rel；扰动的是无关物体时就是 G_irr（有符号）
  S_cmd    = |δp_cmd| / |δp_o|（无方向；无关物体时就是 S_irr）
  G_exec   同 G_cmd，用事件那一步执行前控制器读到的末端位置 eef_ctrl；G_exec_obs 用观测里的 eef_pos
  G_inc    = δuᵀδp_o / |δp_o|²，u = 0.05·clip(a_pos)（增量模式这一步的增量）；增量模式下 G_cmd = G_exec + G_inc
  e_perp   = |δp_exec 垂直于偏移方向的分量|（米）
  E_cmd / E_exec = |δp − δp_o| / |δp_o|（E_follow，命令 / 实际）
  dp_cmd   = |δp_cmd|（米）：0.5 毫米参照只并列报告它与 e_perp 的毫米数，不从指标里减去
无关物体每次只扰动一个，而且不能是任务依赖的物体（目标谓词里出现的物体）：否则报错。
汇总：每条指令内对回合取均值 / 中位，再对指令等权平均。95% 区间用配对聚类自助法：簇 = (指令, 初始状态)，
每条指令内对初始状态有放回重抽；同一次重抽在要比较的模型、种子之间共用（配对）。区间只反映回合抽样，不含训练种子间的差异。

按表示分流（示教生成 v2 的 E1 起；pair_rows 的 rep，不给时与以前完全相同，实验 3c 的报告不变）：
  delta      增量策略、增量模式环境：算增量公式 eef_ctrl + 0.05·clip(a) 与 goal_pos 的残差、G_inc
  delta_abs  增量策略经适配器在绝对模式环境里跑：不算增量公式（适配器按 State 的末端换算，公式不是恒等式），
             改报适配器的 target_check（目标误差，eval_libero.py 的 TargetCheck）；G_inc 照算
  target     末端目标位姿策略（绝对模式）：动作就是目标，不算增量公式与 G_inc（旧 eeft 的 #7 曾因此出现 64.7 毫米的假残差）
representation(results.json) 按 train_args.action_space 与 eval_args.control 给出。
缺配原因（pair_rows 的 diag["missing"]，逐回合种子）：unclosed_base / unclosed_pert（没有闭合事件）、zero_offset（观测偏移为 0，
G 的分母为零）；扰动回合的种子不在基线里（漏配）与同一文件里回合种子重复（重号）直接报错。
0.5 毫米参照的方向核对见 ref_direction：参照回合的单位方向必须与主测同一回合实际观测偏移的单位方向逐位相同。
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

STEP = 0.05                                                         # OSC_POSE 增量模式：动作 1.0 = 5 厘米
B = 2000                                                            # 自助法的重抽次数
INSTR_3C = (1, 7, 2)
NAMES_3C = {1: "#1 碗→炉灶", 7: "#7 奶酪→碗", 2: "#2 酒瓶→柜顶"}
GRID_3C = {(0, 0): "names", (1, 0): "names_aug", (0, 1): "names_objaug", (1, 1): "names_aug_objaug"}   # (设施增强, 物体增强)
_INIT = re.compile(r"init_states\[(\d+)\]$")


# ======================================================================
# 读取与配对
# ======================================================================
def load_run(path, index=None):
    """results.json → (这条指令的 per_instruction 记录, {回合种子: 回合})。index：指令编号；None 时文件里必须只有一条指令。
    同一条指令里回合种子重复（重号）就报错，不静默覆盖。"""
    pi = json.load(open(path))["per_instruction"]
    pl = pi if isinstance(pi, list) else list(pi.values())
    if index is not None:
        pl = [x for x in pl if x.get("index") == index]
    assert len(pl) == 1, f"{path}：找到 {len(pl)} 条指令记录（index={index}）"
    eps = {}
    for e in pl[0]["episodes"]:
        if e["seed"] in eps:
            raise ValueError(f"{path}：回合种子 {e['seed']} 重复（重号）")
        eps[e["seed"]] = e
    return pl[0], eps


def representation(report):
    """results.json（已读入的字典）→ 表示分流的 rep：delta / delta_abs / target（见模块说明）。"""
    space = (report.get("train_args") or {}).get("action_space", "eef_delta")
    control = report["eval_args"].get("control", "delta")
    if space == "eef_target":
        assert control == "absolute", "末端目标位姿策略只能在绝对模式下评估"
        return "target"
    return "delta_abs" if control == "absolute" else "delta"


def cluster_key(ep):
    """回合的初始状态（聚类分析的簇）：官方初始状态 init_states[i] → i（整数），其他起点用 start 的原文。"""
    m = _INIT.match(ep.get("start", ""))
    return int(m.group(1)) if m else ep["start"]


def valid_seeds(pert):
    """扰动回合里的有效回合（--displace real 的结果只存有效回合；保险起见再按 displace.ok 过滤）。"""
    return sorted(s for s, e in pert.items() if (e.get("displace") or {}).get("ok", True))


def goal_objects(goal):
    """目标谓词里出现的名字（谓词名之外的全部参数）：任务依赖的物体就在其中。"""
    return {a for pred in goal for a in pred[1:]}


def displacement(ep):
    """扰动回合的观测偏移（水平 2 维，米）与被扰动的物体。

    eval_libero.py 的 displace 有两种记法：obs_demo 是 DemoPointOffset 的摘要（offset 3 维、按 0.01 毫米舍入，物体在 objects）；
    obs、real 是 choose_displacement 的结果（offset 3 维、完整精度，物体在 object；real 时观测如实，偏移就是真实挪动）。
    有全精度记录 offset_full（--record_full，obs_ref 总有）时用它。一次只扰动一个物体。"""
    d = ep["displace"]
    off = np.array(d.get("offset_full", d["offset"]))
    obj = d.get("object") or d["objects"]
    if isinstance(obj, list):
        assert len(obj) == 1, "一次只能扰动一个物体"
        obj = obj[0]
    return off[:2], obj


def pair_rows(base, pert, k, goal=None, rep=None):
    """一个模型、一条指令（编号 k）：逐配对回合的位置响应与诊断量 → (rows, diag)。

    base / pert：{回合种子: 回合}（load_run 的第二项）。rows 只含两边都闭合过夹爪、观测偏移不为零的配对；diag 是全部配对的诊断量
    （成功、未闭合、提前接触 = 夹爪先碰到物体后下闭合命令、增量公式与 goal_pos 的最大差、事件后一步的 OSC 跟踪误差），
    以及缺配原因 missing（{原因: [回合种子]}）。
    goal：目标谓词（per_instruction 的 goal）；给了就检查被扰动的无关物体不是任务依赖的物体。
    rep：表示分流（见模块说明）；None = 以前的做法（都算增量公式与 G_inc）。"""
    assert rep in (None, "delta", "delta_abs", "target"), rep
    seeds = valid_seeds(pert)
    lost = sorted(set(seeds) - set(base))
    if lost:
        raise ValueError(f"扰动回合的种子不在基线里（漏配）：{lost[:10]}")
    formula = rep in (None, "delta")
    rows, diag = [], dict(n=0, unclosed_b=0, unclosed_p=0, early_b=0, early_p=0, succ_b=0, succ_p=0, formula=0.0 if formula else None,
                          track=[], missing={})
    if rep == "delta_abs":
        diag["target_check"] = {"max_pos": 0.0, "max_ori": 0.0, "episodes": 0}
    miss = lambda why, seed: diag["missing"].setdefault(why, []).append(seed)
    for seed in seeds:
        b, p = base[seed], pert[seed]
        diag["n"] += 1
        diag["succ_b"] += b["success"]
        diag["succ_p"] += p["success"]
        eb, ep = b["events"], p["events"]
        for e, tag in ((eb, "b"), (ep, "p")):
            if e["t_c"] is None:
                diag["unclosed_" + tag] += 1
            if e["t_contact"] is not None and (e["t_c"] is None or e["t_contact"] < e["t_c"]):
                diag["early_" + tag] += 1
            if e["t_c"] is not None:
                if formula:
                    a = np.clip(np.array(e["action"][:3]), -1, 1)
                    diag["formula"] = max(diag["formula"],
                                          float(np.abs(np.array(e["eef_ctrl"]) + STEP * a - np.array(e["goal_pos"])).max()))
                diag["track"].append(float(np.linalg.norm(np.array(e["eef_ctrl_next"])[:2] - np.array(e["goal_pos"])[:2])))
        if rep == "delta_abs":
            for e in (b, p):
                tc = e.get("target_check")
                if tc is None:
                    raise ValueError(f"回合 {seed}：增量策略在绝对模式下没有 target_check")
                t = diag["target_check"]
                t.update(max_pos=max(t["max_pos"], tc["max_pos"]), max_ori=max(t["max_ori"], tc["max_ori"]), episodes=t["episodes"] + 1)
        if eb["t_c"] is None or ep["t_c"] is None:
            if eb["t_c"] is None:
                miss("unclosed_base", seed)
            if ep["t_c"] is None:
                miss("unclosed_pert", seed)
            continue
        do, obj = displacement(p)
        kind = "rel" if obj == ep["object"] else "irr"
        if kind == "irr" and goal is not None and obj in goal_objects(goal):
            raise ValueError(f"无关物体扰动不能用任务依赖的物体：{obj} 在目标谓词 {goal} 里")
        n2 = float(do @ do)
        if not n2 > 0:                                              # 零分母：观测偏移为 0，G 无定义
            miss("zero_offset", seed)
            continue
        x = lambda e, key: np.array(e[key][:2])
        u = lambda e: STEP * np.clip(np.array(e["action"][:2]), -1, 1)
        dp = x(ep, "eef_ctrl") - x(eb, "eef_ctrl")
        dpo = x(ep, "eef_obs") - x(eb, "eef_obs")
        dg = x(ep, "goal_pos") - x(eb, "goal_pos")
        du = u(ep) - u(eb)
        perp = dp - (dp @ do) / n2 * do
        rows.append(dict(seed=seed, cluster=(k, cluster_key(b)), kind=kind, object=obj,
                         G_exec=dp @ do / n2, G_cmd=dg @ do / n2, G_inc=du @ do / n2 if rep != "target" else float("nan"),
                         G_exec_obs=dpo @ do / n2,
                         e_perp=float(np.linalg.norm(perp)),
                         E_cmd=float(np.linalg.norm(dg - do) / np.sqrt(n2)), E_exec=float(np.linalg.norm(dp - do) / np.sqrt(n2)),
                         S_cmd=float(np.linalg.norm(dg) / np.sqrt(n2)), dp_cmd=float(np.linalg.norm(dg)),
                         offset=float(np.sqrt(n2)),
                         contact_any=(eb["t_contact"] is not None and eb["t_contact"] < eb["t_c"]) or
                                     (ep["t_contact"] is not None and ep["t_contact"] < ep["t_c"]),
                         dt_c=ep["t_c"] - eb["t_c"]))
    return rows, diag


# ======================================================================
# 保持率与配对的二元检验
# ======================================================================
def mcnemar_exact(b, c):
    """McNemar 精确检验（双侧）：b、c 是两种不一致的回合数。"""
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def signflip_exact(d):
    """按簇的符号翻转检验（精确，双侧）：d = 每个簇的整数差（如簇内"基线成功 − 扰动成功"之和）。

    统计量 T = Σ d_c；零假设下每个簇的 d_c 独立地取 ±，p = P(|T*| ≥ |T|)。每个簇只有一个回合时与 McNemar 精确检验相同。"""
    d = [int(x) for x in d if x != 0]
    dist = {0: 1.0}
    for x in d:
        nd = {}
        for t, pr in dist.items():
            nd[t + x] = nd.get(t + x, 0.0) + pr / 2
            nd[t - x] = nd.get(t - x, 0.0) + pr / 2
        dist = nd
    T = abs(sum(d))
    return min(1.0, sum(pr for t, pr in dist.items() if abs(t) >= T))


def paired_binary(a, b, seeds):
    """两组逐回合配对的成功（{种子: 回合}）：只有 a 成功、只有 b 成功的回合数，McNemar 与按初始状态聚类的符号翻转 p。"""
    only_a = sum(bool(a[s]["success"]) and not b[s]["success"] for s in seeds)
    only_b = sum(bool(b[s]["success"]) and not a[s]["success"] for s in seeds)
    dc = {}
    for s in seeds:
        c = cluster_key(a[s])
        dc[c] = dc.get(c, 0) + int(a[s]["success"]) - int(b[s]["success"])
    return dict(only_a=only_a, only_b=only_b, p_mcnemar=mcnemar_exact(only_a, only_b), p_cluster=signflip_exact(dc.values()),
                n_clusters=len(dc))


def retention(base, pert):
    """保持率（定义见模块说明）：pert 的有效回合与 base 同种子配对。lost / gained = 基线成功而扰动失败 / 反过来。"""
    seeds = valid_seeds(pert)
    assert seeds, "没有有效的扰动回合"
    lost = sorted(set(seeds) - set(base))
    if lost:
        raise ValueError(f"扰动回合的种子不在基线里（漏配）：{lost[:10]}")
    nb = sum(bool(base[s]["success"]) for s in seeds)
    np_ = sum(bool(pert[s]["success"]) for s in seeds)
    n11 = sum(bool(base[s]["success"]) and bool(pert[s]["success"]) for s in seeds)
    t = paired_binary(base, pert, seeds)
    nan = float("nan")
    return dict(N=len(seeds), N_b=nb, N_p=np_, N_11=n11, R_rel=np_ / nb if nb else nan, R_paired=n11 / nb if nb else nan,
                S_pert=np_ / len(seeds), lost=t["only_a"], gained=t["only_b"], p_mcnemar=t["p_mcnemar"], p_cluster=t["p_cluster"])


def determinism(a, b):
    """零扰动的确定性检查：两次无扰动的运行（同种子）逐回合比较结局与步数；两边都有事件记录时再要求事件逐位相同。"""
    seeds = sorted(set(a) & set(b))
    assert seeds, "两次运行没有共同的回合种子"
    same = lambda s: a[s]["success"] == b[s]["success"] and a[s]["steps"] == b[s]["steps"]
    ev = [s for s in seeds if "events" in a[s] and "events" in b[s]]
    same_ev = lambda s: a[s]["events"] == b[s]["events"]
    differing = [s for s in seeds if not same(s) or (s in ev and not same_ev(s))]
    return dict(n=len(seeds), same_outcome_steps=sum(map(same, seeds)), n_events=len(ev), same_events=sum(map(same_ev, ev)),
                differing=differing, only_a=sorted(set(a) - set(b)), only_b=sorted(set(b) - set(a)))


def ref_direction(main, ref):
    """0.5 毫米参照的方向核对（eval_libero.py --displace obs_ref）：main / ref = {回合种子: 回合}。

    参照回合记下的单位方向 unit 必须与主测同一回合实际观测偏移（offset_full，全精度）重算出的单位方向逐位相同，
    参照偏移 offset_full 必须等于 scale × unit；主测里没有的回合（挪动无效未跑）在参照里应记为缺失。
    → {n, same, differing（方向或大小不一致的种子）, missing_main（参照有、主测没有）, extra（主测有、参照没跑也没记缺失）}。"""
    same, differing, missing_main = 0, [], []
    for seed, e in sorted(ref.items()):
        m = main.get(seed)
        if m is None:
            missing_main.append(seed)
            continue
        v = np.asarray(m["displace"]["offset_full"], dtype=np.float64)[:2]
        u = v / float(np.hypot(v[0], v[1]))
        d = e["displace"]
        sc = d["scale"]
        ok = (d["unit"] == [float(u[0]), float(u[1])] and d["main_offset_full"] == m["displace"]["offset_full"]
              and d["offset_full"] == [float(sc * u[0]), float(sc * u[1]), 0.0])
        same += ok
        if not ok:
            differing.append(seed)
    return dict(n=len(ref), same=same, differing=differing, missing_main=missing_main, extra=sorted(set(main) - set(ref)))


def response_summary(rows):
    """一组配对回合的位置响应概况（毫米的量乘过 1000）：正式扰动与 0.5 毫米参照用同一个函数，并列报告。"""
    if not rows:
        return dict(n=0)
    v = lambda key: np.array([r[key] for r in rows], dtype=np.float64)
    return dict(n=len(rows), offset_mm=1000 * float(np.median(v("offset"))),
                G_cmd_mean=float(v("G_cmd").mean()), G_cmd_median=float(np.median(v("G_cmd"))),
                S_cmd_median=float(np.median(v("S_cmd"))), E_cmd_median=float(np.median(v("E_cmd"))),
                dp_cmd_mm_median=1000 * float(np.median(v("dp_cmd"))), dp_cmd_mm_p95=1000 * float(np.percentile(v("dp_cmd"), 95)),
                e_perp_mm_median=1000 * float(np.median(v("e_perp"))), e_perp_mm_p95=1000 * float(np.percentile(v("e_perp"), 95)))


# ======================================================================
# 汇总与配对聚类自助法
# ======================================================================
def cluster_universe(runs_by_k):
    """每条指令的簇（初始状态）全集：{k: 排好序的簇列表}。runs_by_k：{k: [{种子: 回合}, ...]}（取全部运行的并集）。"""
    out = {}
    for k, runs in runs_by_k.items():
        keys = {cluster_key(e) for run in runs for e in run.values()}
        out[k] = sorted(keys, key=lambda c: (isinstance(c, str), c))
    return out


def boot_indices(universe, b=B, seed=0):
    """配对聚类自助法的重抽：b 次，每次 {k: 有放回抽出的簇列表}（每条指令抽 len(全集) 个）。

    同一份重抽要在所有要比较的模型、种子之间共用。随机数：np.random.default_rng(seed)，依次对每次、每条指令
    （universe 的顺序）调用 integers(0, n, n)——与实验 3c 原先的分析脚本相同（簇全集是 0~49 时逐位相同）。"""
    rng = np.random.default_rng(seed)
    return [{k: [cl[i] for i in rng.integers(0, len(cl), len(cl))] for k, cl in universe.items()} for _ in range(b)]


def stat(rows_by_k, key, idx_by_k=None, f=np.mean, instrs=INSTR_3C):
    """三条（instrs）指令等权平均：每条指令内对回合取 f，再对指令取平均（nanmean）。

    rows_by_k：{k: (rows, diag)}；idx_by_k：一次重抽（boot_indices 的一项），None = 原样。重抽时按抽出的簇依次放入
    该簇的全部回合（簇内保持原来的顺序），所以同一份重抽在不同模型之间对应同一批初始状态。"""
    vals = []
    for k in instrs:
        rows = rows_by_k[k][0]
        if idx_by_k is None:
            v = [r[key] for r in rows]
        else:
            byc = {}
            for r in rows:
                byc.setdefault(r["cluster"][1], []).append(r[key])
            v = [x for c in idx_by_k[k] for x in byc.get(c, [])]
        vals.append(f(v) if len(v) else np.nan)
    return float(np.nanmean(vals))


def stat_boot(rows_by_k, key, boots, f=np.mean, instrs=INSTR_3C):
    """stat 的自助分布（与逐次调用 stat 的结果逐位相同，只是每个簇的值只整理一次）。"""
    byc = {}
    for k in instrs:
        byc[k] = {}
        for r in rows_by_k[k][0]:
            byc[k].setdefault(r["cluster"][1], []).append(r[key])
    out = np.empty(len(boots))
    for i, idx in enumerate(boots):
        vals = []
        for k in instrs:
            v = [x for c in idx[k] for x in byc[k].get(c, [])]
            vals.append(f(v) if len(v) else np.nan)
        out[i] = float(np.nanmean(vals))
    return out


def ci(x):
    """自助分布的 95% 百分位区间。"""
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


# ======================================================================
# 实验 3c 的报告
# ======================================================================
def model_rows_3c(root, model):
    """一个模型的 3c 数据：{k: (rows, diag)}，以及原始回合 {k: (base, pert, per_instruction)}。"""
    rows, raw = {}, {}
    for k in INSTR_3C:
        rb, base = load_run(f"{root}/{model}/exp3c_i{k}_base/results.json")
        rp, pert = load_run(f"{root}/{model}/exp3c_i{k}_obsdemo/results.json")
        assert base.keys() == pert.keys()
        rows[k] = pair_rows(base, pert, k, rp.get("goal"))
        raw[k] = (base, pert, rp)
    return rows, raw


def report_3c(root):
    """实验 3c 的报告（markdown 行）：前五节与原先的分析脚本逐字相同，之后是新指标。"""
    seeds = {0: "", 1: "_s1"}
    loaded = {(s, ij): model_rows_3c(root, GRID_3C[ij] + suf) for s, suf in seeds.items() for ij in GRID_3C}
    data = {key: v[0] for key, v in loaded.items()}
    extra, extra_raw = {}, {}
    for s, suf in seeds.items():
        m = f"names_aug_objaug_eeft{suf}"
        if all(Path(f"{root}/{m}/exp3c_i{k}_obsdemo/results.json").exists() for k in INSTR_3C):
            extra[s], extra_raw[s] = model_rows_3c(root, m)
    universe = cluster_universe({k: [v[1][k][0] for v in loaded.values()] for k in INSTR_3C})
    boots = boot_indices(universe)
    out = []
    pr = lambda *a: out.append(" ".join(str(x) for x in a))

    pr("## 每个模型（三条指令等权平均；95% 区间为聚类自助法）\n")
    pr("| 种子 | 模型 | 配对数 | G_cmd 均值 [95%] | G_cmd 中位 | G_exec 均值 | G_inc 均值 | G_exec（观测位置） | e_⊥ 中位（毫米） | E_follow 命令 / 实际（中位） | 判定 |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|")
    for (s, ij), rows in sorted(data.items()):
        g = stat(rows, "G_cmd")
        lo, hi = ci(stat_boot(rows, "G_cmd", boots))
        verdict = "基本不跟随" if hi < 0.2 else ("跟随" if lo > 0.3 else "介于之间（不下结论）")
        n = sum(len(rows[k][0]) for k in INSTR_3C)
        pr(f"| {s} | {GRID_3C[ij]} | {n} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {stat(rows, 'G_cmd', f=np.median):.3f} | "
           f"{stat(rows, 'G_exec'):.3f} | {stat(rows, 'G_inc'):.3f} | {stat(rows, 'G_exec_obs'):.3f} | "
           f"{1000 * stat(rows, 'e_perp', f=np.median):.2f} | "
           f"{stat(rows, 'E_cmd', f=np.median):.2f} / {stat(rows, 'E_exec', f=np.median):.2f} | {verdict} |")

    pr("\n## 2×2 判定（主指标 G_cmd，三条指令等权平均）\n")
    any_gt1 = any(stat(rows, "G_cmd") > 1 for rows in data.values())
    key = "E_cmd" if any_gt1 else "G_cmd"
    pr(f"有模型的平均 G_cmd > 1：{any_gt1} → 判定用 {key}")
    vals = {}
    for s in seeds:
        G = {ij: stat(data[(s, ij)], key) for ij in GRID_3C}
        Gb = {ij: stat_boot(data[(s, ij)], key, boots) for ij in GRID_3C}
        d_obj = ((G[0, 1] - G[0, 0]) + (G[1, 1] - G[1, 0])) / 2
        d_fix = ((G[1, 0] - G[0, 0]) + (G[1, 1] - G[0, 1])) / 2
        inter = G[1, 1] - G[1, 0] - G[0, 1] + G[0, 0]
        db_obj = ((Gb[0, 1] - Gb[0, 0]) + (Gb[1, 1] - Gb[1, 0])) / 2
        db_fix = ((Gb[1, 0] - Gb[0, 0]) + (Gb[1, 1] - Gb[0, 1])) / 2
        dbi = Gb[1, 1] - Gb[1, 0] - Gb[0, 1] + Gb[0, 0]
        vals[s] = (d_obj, db_obj, d_fix, db_fix, inter, dbi)
        pr(f"种子 {s}：Δ_obj = {d_obj:+.3f} [{ci(db_obj)[0]:+.3f}, {ci(db_obj)[1]:+.3f}]；Δ_fix = {d_fix:+.3f} "
           f"[{ci(db_fix)[0]:+.3f}, {ci(db_fix)[1]:+.3f}]；I = {inter:+.3f} [{ci(dbi)[0]:+.3f}, {ci(dbi)[1]:+.3f}]（只描述）")
    pooled_obj = (vals[0][1] + vals[1][1]) / 2
    pooled_fix = (vals[0][3] + vals[1][3]) / 2
    po, pf = (vals[0][0] + vals[1][0]) / 2, (vals[0][2] + vals[1][2]) / 2
    lo, hi = ci(pooled_obj)
    pr(f"合并：Δ_obj = {po:+.3f} [{lo:+.3f}, {hi:+.3f}]；Δ_fix = {pf:+.3f} [{ci(pooled_fix)[0]:+.3f}, {ci(pooled_fix)[1]:+.3f}]")
    if key == "G_cmd":
        weak = vals[0][0] < 0 and vals[1][0] < 0 and hi < 0
        one = (vals[0][0] < 0) != (vals[1][0] < 0)
    else:
        weak = vals[0][0] > 0 and vals[1][0] > 0 and lo > 0
        one = (vals[0][0] > 0) != (vals[1][0] > 0)
    pr(f"判据「物体增强削弱跟随」：{'成立' if weak else ('不一致（只有一个种子方向符合）' if one else '不成立')}")

    pr("\n## 逐条指令（只描述；每格：G_cmd 均值 / 中位，G_exec 均值，G_inc 均值，e_⊥ 中位毫米，配对数）\n")
    pr("| 种子 | 模型 | " + " | ".join(NAMES_3C[k] for k in INSTR_3C) + " |")
    pr("|---|---|" + "---|" * len(INSTR_3C))
    allrows = sorted(data.items()) + [((s, "eeft"), r) for s, r in sorted(extra.items())]
    for (s, ij), rows in allrows:
        name = GRID_3C[ij] if ij in GRID_3C else "names_aug_objaug_eeft（绝对模式）"
        cells = []
        for k in INSTR_3C:
            rr = rows[k][0]
            if not rr:
                cells.append("—")
                continue
            a = lambda key, f=np.mean: f([r[key] for r in rr])
            cells.append(f"{a('G_cmd'):.2f} / {a('G_cmd', np.median):.2f}，{a('G_exec'):.2f}，{a('G_inc'):.2f}，"
                         f"{1000 * a('e_perp', np.median):.1f}，n={len(rr)}")
        pr(f"| {s} | {name} | " + " | ".join(cells) + " |")

    pr("\n## 诊断量（每格：基线 / 扰动）\n")
    pr("| 种子 | 模型 | 指令 | 成功 | 未闭合 | 提前接触（t_contact < t_c） | 事件步数差 中位 | 配对里至少一边提前接触 | OSC 跟踪误差（事件后一步，水平）中位 / 95 分位（毫米） | 公式 vs goal_pos 最大差 |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    for (s, ij), rows in allrows:
        name = GRID_3C[ij] if ij in GRID_3C else "eeft"
        for k in INSTR_3C:
            rr, dg = rows[k]
            tr = np.array(dg["track"]) * 1000
            dtc = np.median([r["dt_c"] for r in rr]) if rr else np.nan
            ca = sum(r["contact_any"] for r in rr)
            pr(f"| {s} | {name} | {k} | {dg['succ_b']} / {dg['succ_p']} | {dg['unclosed_b']} / {dg['unclosed_p']} | {dg['early_b']} / {dg['early_p']} | "
               f"{dtc:+.0f} | {ca}/{len(rr)} | {np.median(tr):.2f} / {np.percentile(tr, 95):.2f} | {dg['formula']:.1e} |")

    pr("\n## 按接触分组（只作机制诊断；G_cmd 均值，三条指令合并）\n")
    pr("| 种子 | 模型 | 两边都无提前接触 | 至少一边有 |")
    pr("|---|---|---|---|")
    for (s, ij), rows in allrows:
        name = GRID_3C[ij] if ij in GRID_3C else "eeft"
        rr = [r for k in INSTR_3C for r in rows[k][0]]
        a = [r["G_cmd"] for r in rr if not r["contact_any"]]
        b = [r["G_cmd"] for r in rr if r["contact_any"]]
        pr(f"| {s} | {name} | {np.mean(a):.3f}（n={len(a)}） | {np.mean(b) if b else float('nan'):.3f}（n={len(b)}） |")

    # ---------------- 新指标（2026-12-19 起；原先的分析脚本没有这些） ----------------
    pr("\n## 新指标：保持率（只改观测，基线 → 扰动；McNemar 与按初始状态聚类的符号翻转检验都是双侧）\n")
    pr("| 种子 | 模型 | 指令 | N | N_b → N_p | N_11 | R_rel | R_paired | S_pert | 失去 / 得到 | McNemar p | 聚类 p |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|---|")
    allraw = sorted((key, v[1]) for key, v in loaded.items()) + [((s, "eeft"), r) for s, r in sorted(extra_raw.items())]
    for (s, ij), raw in allraw:
        name = GRID_3C[ij] if ij in GRID_3C else "eeft"
        for k in INSTR_3C:
            t = retention(raw[k][0], raw[k][1])
            pr(f"| {s} | {name} | {k} | {t['N']} | {t['N_b']} → {t['N_p']} | {t['N_11']} | {t['R_rel']:.2f} | {t['R_paired']:.2f} | "
               f"{t['S_pert']:.2f} | {t['lost']} / {t['gained']} | {t['p_mcnemar']:.2g} | {t['p_cluster']:.2g} |")

    pr("\n## 新指标：位置响应的无方向量（被操作物体；S_cmd = ‖δp_cmd‖ / ‖δp_o‖，三条指令合并的中位）\n")
    pr("| 种子 | 模型 | 配对数 | 偏移中位（毫米） | S_cmd 中位 | ‖δp_cmd‖ 中位 / 95 分位（毫米） | e_⊥ 中位 / 95 分位（毫米） | 无关物体扰动（G_irr、S_irr） |")
    pr("|---|---|---|---|---|---|---|---|")
    for (s, ij), rows in allrows:
        name = GRID_3C[ij] if ij in GRID_3C else "eeft"
        rr = [r for k in INSTR_3C for r in rows[k][0]]
        q = response_summary([r for r in rr if r["kind"] == "rel"])
        n_irr = sum(r["kind"] == "irr" for r in rr)
        pr(f"| {s} | {name} | {q['n']} | {q['offset_mm']:.1f} | {q['S_cmd_median']:.3f} | {q['dp_cmd_mm_median']:.2f} / {q['dp_cmd_mm_p95']:.2f} | "
           f"{q['e_perp_mm_median']:.2f} / {q['e_perp_mm_p95']:.2f} | {'没有这类运行' if n_irr == 0 else n_irr} |")
    pr("\n0.5 毫米参照：实验 3c 没有这类运行（以后用 eval_libero.py --displace obs --displace_scale 0.0005 跑，用 pair 命令的 --ref 并列报告）。")

    pr("\n## 附加对照的区间（eeft，G_cmd 均值 [95%]，与上面共用同一份重抽）\n")
    for s, rows in sorted(extra.items()):
        lo, hi = ci(stat_boot(rows, "G_cmd", boots))
        pr(f"- 种子 {s}：names_aug_objaug_eeft {stat(rows, 'G_cmd'):.3f} [{lo:.3f}, {hi:.3f}]")

    pr("\n## 新指标：零扰动的确定性检查（同种子、无扰动的两次运行）\n")
    a_path, b_path = f"{root}/names_aug_objaug/exp3c_i{{k}}_base", f"{root}/names_aug_objaug/exp3_i{{k}}_base"
    if all(Path(b_path.format(k=k), "results.json").exists() for k in INSTR_3C):
        for k in INSTR_3C:
            _, a = load_run(Path(a_path.format(k=k), "results.json"))
            _, b = load_run(Path(b_path.format(k=k), "results.json"))
            d = determinism(a, b)
            pr(f"- names_aug_objaug #{k}：exp3c_i{k}_base 对 exp3_i{k}_base，结局与步数相同 {d['same_outcome_steps']}/{d['n']}"
               f"（后者没有事件记录，事件比较 {d['n_events']} 个）")
    else:
        pr("- 没有可比较的两次无扰动运行。")
    return out


# ======================================================================
# 一个模型、一条指令的全部指标（pair 命令）
# ======================================================================
def report_pair(base_path, pert_path, index=None, ref_path=None, repeat_path=None, b=B, seed=0):
    rb, base = load_run(base_path, index)
    rp, pert = load_run(pert_path, index)
    k = rp["index"]
    out = [f"## 指令 #{k} {rp['text']}：{pert_path} 对 {base_path}\n"]
    t = retention(base, pert)
    out.append(f"- 保持率：N = {t['N']}，N_b = {t['N_b']}，N_p = {t['N_p']}，N_11 = {t['N_11']}；R_rel = {t['R_rel']:.3f}，"
               f"R_paired = {t['R_paired']:.3f}，S_pert = {t['S_pert']:.3f}；失去 {t['lost']} / 得到 {t['gained']}，"
               f"McNemar p = {t['p_mcnemar']:.3g}，聚类符号翻转 p = {t['p_cluster']:.3g}")
    if not all("events" in e for e in pert.values()):
        out.append("- 没有事件记录（--record_events），不算位置响应。")
        return out
    rows, diag = pair_rows(base, pert, k, rp.get("goal"))
    boots = boot_indices(cluster_universe({k: [base]}), b, seed)
    for kind, label in (("rel", "被操作物体（G_rel、E_follow）"), ("irr", "无关物体（G_irr、S_irr）")):
        rr = [r for r in rows if r["kind"] == kind]
        if not rr:
            continue
        sub = {k: (rr, diag)}
        g, (lo, hi) = stat(sub, "G_cmd", instrs=(k,)), ci(stat_boot(sub, "G_cmd", boots, instrs=(k,)))
        s_, (slo, shi) = stat(sub, "S_cmd", instrs=(k,)), ci(stat_boot(sub, "S_cmd", boots, instrs=(k,)))
        q = response_summary(rr)
        out.append(f"- {label}，物体 {rr[0]['object']}，配对 {q['n']}：G_cmd 均值 {g:.3f} [{lo:.3f}, {hi:.3f}]（中位 {q['G_cmd_median']:.3f}）；"
                   f"S_cmd 均值 {s_:.3f} [{slo:.3f}, {shi:.3f}]（中位 {q['S_cmd_median']:.3f}）；E_follow 中位 {q['E_cmd_median']:.2f}；"
                   f"|δp_cmd| 中位 / 95 分位 {q['dp_cmd_mm_median']:.3f} / {q['dp_cmd_mm_p95']:.3f} 毫米；"
                   f"e_⊥ {q['e_perp_mm_median']:.3f} / {q['e_perp_mm_p95']:.3f} 毫米；偏移中位 {q['offset_mm']:.2f} 毫米")
    if ref_path:
        rr_, ref = load_run(ref_path, index)
        q = response_summary(pair_rows(base, ref, k, rr_.get("goal"))[0])
        out.append(f"- 0.5 毫米参照（{ref_path}，只并列报告，不相减）：配对 {q['n']}，偏移中位 {q['offset_mm']:.2f} 毫米；"
                   f"|δp_cmd| 中位 / 95 分位 {q['dp_cmd_mm_median']:.3f} / {q['dp_cmd_mm_p95']:.3f} 毫米；"
                   f"e_⊥ {q['e_perp_mm_median']:.3f} / {q['e_perp_mm_p95']:.3f} 毫米")
    if repeat_path:
        _, rep = load_run(repeat_path, index)
        d = determinism(base, rep)
        out.append(f"- 零扰动确定性检查（{repeat_path}）：结局与步数相同 {d['same_outcome_steps']}/{d['n']}，"
                   f"事件逐位相同 {d['same_events']}/{d['n_events']}；不同的回合 {d['differing'][:10]}")
    return out


# ======================================================================
# 自检（合成数据）
# ======================================================================
def _ep(seed, start, success, goal, ctrl, obs=None, act=(0, 0, 0), t_c=10, t_contact=None, obj="cream_cheese_1",
        displace=None, steps=50):
    e = {"seed": seed, "start": start, "success": success, "steps": steps,
         "events": {"action": [*act, 0, 0, 0, 1], "eef_obs": list(obs if obs is not None else ctrl), "eef_ctrl": list(ctrl),
                    "goal_pos": list(goal), "eef_ctrl_next": list(goal), "eef_obs_next": list(goal), "t_c": t_c,
                    "t_contact": t_contact, "object": obj}}
    if displace is not None:
        e["displace"] = displace
    return e


def _selftest():
    off = [0.02, 0.0, 0.0]
    base = {7000: _ep(7000, "init_states[0]", True, goal=[0.1, 0.2, 0.9], ctrl=[0.1, 0.2, 0.95])}
    pert = {7000: _ep(7000, "init_states[0]", False, goal=[0.11, 0.205, 0.9], ctrl=[0.104, 0.203, 0.95],
                      displace={"offset": off, "objects": ["cream_cheese_1"], "kind": "demo_point"})}
    rows, _ = pair_rows(base, pert, 7, goal=[["on", "cream_cheese_1", "akita_black_bowl_1"]])
    r = rows[0]
    assert r["kind"] == "rel" and abs(r["G_cmd"] - 0.5) < 1e-12 and abs(r["G_exec"] - 0.2) < 1e-12
    assert abs(r["S_cmd"] - math.hypot(0.01, 0.005) / 0.02) < 1e-12 and abs(r["e_perp"] - 0.003) < 1e-12
    assert abs(r["E_cmd"] - math.hypot(-0.01, 0.005) / 0.02) < 1e-12
    t = retention(base, pert)
    assert (t["N"], t["N_b"], t["N_p"], t["N_11"], t["R_paired"], t["S_pert"]) == (1, 1, 0, 0, 0.0, 0.0)
    assert abs(mcnemar_exact(13, 2) - 0.00738525390625) < 1e-15 and abs(signflip_exact([1] * 13 + [-1] * 2) - mcnemar_exact(13, 2)) < 1e-15
    print("follow 自检通过：G、S、e_⊥、E_follow、保持率、McNemar 与符号翻转检验")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    a3 = sub.add_parser("exp3c", help="实验 3c 的报告（读 <root>/<模型>/exp3c_i{1,7,2}_{base,obsdemo}/results.json）")
    a3.add_argument("--root", default="runs/libero")
    ap_ = sub.add_parser("pair", help="一个模型、一条指令的全部指标")
    ap_.add_argument("base")
    ap_.add_argument("pert")
    ap_.add_argument("--index", type=int, default=None)
    ap_.add_argument("--ref", default=None)
    ap_.add_argument("--repeat", default=None)
    args = ap.parse_args()
    if args.cmd == "exp3c":
        print("\n".join(report_3c(args.root)))
    elif args.cmd == "pair":
        print("\n".join(report_pair(args.base, args.pert, args.index, args.ref, args.repeat)))
    else:
        _selftest()


if __name__ == "__main__":
    main()
