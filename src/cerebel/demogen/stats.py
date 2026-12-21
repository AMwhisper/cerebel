"""示教生成 v2 · P1 的统计（只用 numpy）：示教里"抓取位置 ↔ 物体初始位置"的关系、生成后的理论预测、按初始状态的 ICC。

记号（单条指令内，每条训练示教一个样本）：
  x = 被操作物体第 0 帧的水平位置；e = 事件（第一次闭合命令）那一步 EefTarget 标签的水平位置（基座系）。
  基座系与世界系只差平移（基座与世界平行），居中之后两者一样。
标量斜率（两轴合在一起）  β = Σ(x − x̄)ᵀ(e − ē) / Σ|x − x̄|²
逐轴带截距回归            e_j = α_j + β_j·x_j + ε，β_j = Cov(x_j, e_j) / Var(x_j)，R²_j = Cov² / (Var(x_j)·Var(e_j))
生成后的理论预测（逐轴）：生成示教把物体和整条命令一起平移 o（o 与 x、e 独立，Var(o_j) = D），
  所以 x′ = x + o、e′ = e + o：
    V = Var(x)，C = Cov(x, e)，D = 偏移的附加方差
    R′² = (C + D)² / ((V + D)(Var(e) + D))
    ΔMSE = C² / V（用 x 线性预测 e 比只用均值少的均方误差），ΔMSE′ = (C + D)² / (V + D)
  圆盘（半径 r_max）内按面积均匀抽样：每轴 Var = r_max² / 4；混合比例 q（其余是原始示教，o = 0）：D = q·r_max² / 4。
  理论预测里的方差、协方差都按总体（除以 n）；残差标准差按样本（除以 n − 1）。
ICC（单向随机效应、方差分析形式）：g 个簇、每簇 k 个回合，
  MSB = k·Σ(ȳ_c − ȳ)² / (g − 1)，MSW = ΣΣ(y − ȳ_c)² / (g(k − 1))，ICC = (MSB − MSW) / (MSB + (k − 1)·MSW)。
"""
import numpy as np


def scalar_beta(x, e):
    """x、e：[n, 2]。返回 β。"""
    dx, de = x - x.mean(0), e - e.mean(0)
    return float(np.sum(dx * de) / np.sum(dx * dx))


def scalar_beta_boot(x, e, b=10000, seed=42):
    """按示教有放回重抽 b 次的 β（np.random.default_rng(seed)，每次 integers(0, n, n)）。"""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        out[i] = scalar_beta(x[idx], e[idx])
    return out


def residual_std(x, e, beta):
    """标量斜率的残差 r = (e − ē) − β(x − x̄) 的逐轴标准差（样本标准差，除以 n − 1）。"""
    r = (e - e.mean(0)) - beta * (x - x.mean(0))
    return r.std(0, ddof=1)


def axis_regression(x, e):
    """逐轴带截距回归 → {"beta": [2], "alpha": [2], "r2": [2], "V": [2], "C": [2], "Ve": [2]}（总体方差、协方差）。"""
    dx, de = x - x.mean(0), e - e.mean(0)
    V, C, Ve = (dx * dx).mean(0), (dx * de).mean(0), (de * de).mean(0)
    beta = C / V
    return {"beta": beta, "alpha": e.mean(0) - beta * x.mean(0), "r2": C * C / (V * Ve), "V": V, "C": C, "Ve": Ve}


def axis_regression_weighted(x, e, w):
    """加权的逐轴带截距回归（G1 报告 (d) 层：原始与生成两侧按计划采样权重合在一起）。w：[n] 非负权重（内部归一化）。
    加权均值、加权总体方差与协方差；权重相等时与 axis_regression 相同（数值上到舍入误差）。返回的键同 axis_regression。"""
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    mx, me = w @ x, w @ e
    dx, de = x - mx, e - me
    V, C, Ve = w @ (dx * dx), w @ (dx * de), w @ (de * de)
    beta = C / V
    return {"beta": beta, "alpha": me - beta * mx, "r2": C * C / (V * Ve), "V": V, "C": C, "Ve": Ve}


def theory(V, C, Ve, D):
    """生成后的理论值（逐轴）：(R′², ΔMSE, ΔMSE′)。单位与输入一致（如 mm²）。"""
    return (C + D) ** 2 / ((V + D) * (Ve + D)), C * C / V, (C + D) ** 2 / (V + D)


def disk_var(r_max, q=1.0):
    """圆盘内按面积均匀抽样的每轴方差 × 混合比例 q：q·r_max² / 4。"""
    return q * r_max * r_max / 4


def icc_anova(groups):
    """ICC（方差分析形式）。groups：每个簇的取值列表（每簇个数相同）。"""
    y = [np.asarray(g, dtype=np.float64) for g in groups]
    k = len(y[0])
    assert all(len(g) == k for g in y) and k > 1, "每个簇的回合数必须相同且 > 1"
    g = len(y)
    means = np.array([v.mean() for v in y])
    grand = means.mean()
    msb = k * np.sum((means - grand) ** 2) / (g - 1)
    msw = sum(np.sum((v - v.mean()) ** 2) for v in y) / (g * (k - 1))
    den = msb + (k - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


if __name__ == "__main__":                                          # 自检
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2))
    e = 1.5 * x + 0.1 * rng.normal(size=(200, 2))
    assert abs(scalar_beta(x, e) - 1.5) < 0.05
    reg = axis_regression(x, e)
    assert np.allclose(reg["beta"], 1.5, atol=0.05) and np.all(reg["r2"] > 0.98)
    r2, d0, d1 = theory(1.0, 1.0, 1.0, 0.0)
    assert r2 == 1 and d0 == d1 == 1
    rw = axis_regression_weighted(x, e, np.ones(len(x)))
    assert all(np.allclose(rw[k], reg[k], rtol=1e-12, atol=1e-12) for k in reg)
    assert icc_anova([[1, 1], [0, 0], [1, 1], [0, 0]]) == 1.0 and icc_anova([[1, 0], [0, 1]]) < 0
    print("demogen.stats 自检通过")
