"""示教生成 v2 · P2.5：零偏移重放的忠实度对照（只用 numpy；记录来自 demogen.replay 的重放与子步记录器）。

穿透按五类（手指与非机器人的接触，按接触对象分）：
  grasped   被抓物体（被操作物体）
  target    放置目标：目标谓词里除被操作物体以外的参数对应的物体或设施（区域名以设施名开头，如 flat_stove_1_cook_region → flat_stove_1）
  other_obj 其他物体
  fixture   放置目标以外的设施
  table     桌面（以及 world）
阶段：settle（保持落稳的步）、replay（正式重放的全部步）、过渡窗口（虚拟窗口 W1 = [0, L)、W2 = [t_lift, t_lift + L)）；
分辨率：500 Hz = 全部子步，20 Hz = 每个策略步的第 0 个子步（与原始示教的状态帧可比）。
抓取漂移：D_p、D_R 在 [t_lift, t_lift + L) 上（20 Hz 策略步的状态）；原始示教用提取文件的状态帧在同一段帧上算
  （TCP 朝向 = 手部刚体的朝向 · StateSpec.tcp_offset，物体位姿取 obj_pos / obj_quat）。
忠实度：F = 终态谓词成立 ∧ D_p^g(15) ≤ D_p^orig(15) + δ_p ∧ D_R^g(15) ≤ D_R^orig(15) + δ_R（δ_p = 5 毫米，δ_R = 5°）。
机制量（只记录）：每步设置目标时 e = p* − p（读回的目标 − 控制器读到的实际位置）的 E₂ = ‖e‖₂、E_∞ = max|e_j|；
  E_∞ > 50 毫米说明这个目标不能用同一时刻的合法增量（|a| ≤ 1，5 厘米）表达。
自由空间的单步响应比例（增量模式）：Δp = p(t+1) − p(t)，a = 这一步的位置命令，
  α_norm = ‖Δp‖ / (s_p‖a‖)，α_∥ = Δpᵀa / (s_p‖a‖²)；只用满足 FREE_SPACE 条件的步（见 free_space_steps）。
"""
import numpy as np

from cerebel.actions import quat_to_mat
from cerebel.demogen.replay import ROBOT, FINGERS, contact_violations, stability
from cerebel.envs.libero.specs import OBJECTS

CATS = ("grasped", "target", "other_obj", "fixture", "table")
DELTA_P, DELTA_R = 0.005, np.radians(5.0)
S_P = 0.05
FREE_SPACE = {"above_grasp": 0.08, "max_angle_deg": 15.0, "max_ratio": 1.25, "min_disp": 0.010}


def target_classes(goal, obj, classes):
    """放置目标对应的类别名集合。"""
    out = set()
    for pred in goal:
        for a in pred[1:]:
            if a == obj:
                continue
            for c in classes:
                if a == c or a.startswith(c + "_"):
                    out.add(c)
    return out


def category_map(classes, obj, objects, fixtures, targets):
    """类别下标 → 五类的下标（机器人为 −1）。"""
    out = []
    for c in classes:
        if c in ROBOT:
            out.append(-1)
        elif c == obj:
            out.append(CATS.index("grasped"))
        elif c in targets:
            out.append(CATS.index("target"))
        elif c in objects:
            out.append(CATS.index("other_obj"))
        elif c in fixtures:
            out.append(CATS.index("fixture"))
        else:
            out.append(CATS.index("table"))
    return np.array(out)


def phase_masks(rec, step, t_lift, windows):
    """子步行的阶段掩码 {名字: [N] bool}：settle、replay，以及 windows 里的每个虚拟窗口 {名字: (a, L)}。"""
    meta = rec["meta"]
    out = {"settle": meta[:, 2] == 2, "replay": step >= 0}
    for name, (a, L) in windows.items():
        out[name] = (step >= a) & (step < a + L)
    return out


def penetration_table(rec, cat_map, masks):
    """手指与非机器人接触的最大穿透：{阶段: {五类: {"500": 米, "20": 米}}}（没有接触为 0）。"""
    cc, sub, depth = rec["contact_class"], rec["contact_sub"], rec["contact_depth"]
    fin = [rec["classes"].index(c) for c in FINGERS]
    is_f = np.isin(cc, fin)
    other = np.where(is_f[:, 0], cc[:, 1], cc[:, 0])
    cat = cat_map[other]
    ok = (is_f[:, 0] | is_f[:, 1]) & (cat >= 0)
    sub0 = rec["meta"][sub, 1] == 0
    out = {}
    for ph, m in masks.items():
        sel = ok & m[sub]
        out[ph] = {}
        for k, c in enumerate(CATS):
            s = sel & (cat == k)
            out[ph][c] = {"500": float(depth[s].max()) if s.any() else 0.0,
                          "20": float(depth[s & sub0].max()) if (s & sub0).any() else 0.0}
    return out


def max_penetration_detail(rec, step, goal_pos, cat_map):
    """正式重放里（500 Hz）手指最大穿透的那个接触：深度、五类、重放步、子步号，那一刻的实际位置误差 ‖p*(t) − p‖、
    TCP 速度（到下一子步的差分）、接触法向力（记录器开了 forces 时）。"""
    cc, sub, depth = rec["contact_class"], rec["contact_sub"], rec["contact_depth"]
    fin = [rec["classes"].index(c) for c in FINGERS]
    is_f = np.isin(cc, fin)
    other = np.where(is_f[:, 0], cc[:, 1], cc[:, 0])
    sel = (is_f[:, 0] | is_f[:, 1]) & (cat_map[other] >= 0) & (step[sub] >= 0)
    if not sel.any():
        return None
    j = int(np.argmax(np.where(sel, depth, -1.0)))
    r, t = int(sub[j]), int(step[sub[j]])
    tcp = rec["tcp_pos"]
    speed = float(np.linalg.norm(tcp[r + 1] - tcp[r]) / 0.002) if r + 1 < len(tcp) else None
    f = rec.get("contact_force")
    return {"depth": float(depth[j]), "category": CATS[cat_map[other[j]]], "step": t, "substep": int(rec["meta"][r, 1]),
            "pos_error": float(np.linalg.norm(goal_pos[t] - tcp[r])), "tcp_speed": speed,
            "normal_force": None if f is None or np.isnan(f[j]) else float(f[j])}


def violations_detail(rec, step, windows, obj, support, t_lift):
    """严格规则在虚拟窗口里的违规（windows：[(1 或 2, a, L)]）→ {"n", "first"（窗口、相对步号、原因）, "by_reason"（条数）,
    "durations_ms"（每段连续违规接触的持续时间：同一原因、连续子步）}。相对步号：W1 相对 0，W2 相对 t_lift。"""
    v = contact_violations(rec, step, windows, obj, support)
    out = {"n": len(v), "first": None, "by_reason": {}, "durations_ms": []}
    if not v:
        return out
    row, t, w, why = v[0]
    out["first"] = {"window": w, "step": t, "rel_step": t - (0 if w == 1 else t_lift), "reason": why}
    runs = {}
    for row, t, w, why in v:
        out["by_reason"][why] = out["by_reason"].get(why, 0) + 1
        runs.setdefault(why, set()).add(row)
    for why, rows in runs.items():
        rows = sorted(rows)
        n = 1
        for a, b in zip(rows, rows[1:]):
            if b == a + 1:
                n += 1
            else:
                out["durations_ms"].append(2 * n)
                n = 1
        out["durations_ms"].append(2 * n)
    return out


def target_error(goal_pos, tcp0):
    """每步设置目标时的 e = p* − p → (E₂ [T], E_∞ [T])（米）。"""
    e = np.asarray(goal_pos) - np.asarray(tcp0)
    return np.linalg.norm(e, axis=1), np.abs(e).max(axis=1)


def robot_contact_steps(rec, step, T):
    """每个重放步（500 Hz 的全部子步）里有没有机器人与非机器人的接触 → [T] bool。"""
    cc, sub = rec["contact_class"], rec["contact_sub"]
    rob = [rec["classes"].index(c) for c in ROBOT]
    r = np.isin(cc, rob)
    sel = r[:, 0] ^ r[:, 1]
    out = np.zeros(T, bool)
    s = step[sub[sel]]
    out[s[(s >= 0) & (s < T)]] = True
    return out


def free_space_steps(pos, actions, t_c, contact, cond=FREE_SPACE):
    """满足自由空间条件的步 t（Δp = pos[t+1] − pos[t]）→ (t 列表, α_norm, α_∥)。条件：
      t < t_c；pos[t] 的高度比抓取高度（pos[t_c] 的 z）高至少 80 毫米；以 t 为中间的连续三个命令（t−1, t, t+1）两两方向夹角 ≤ 15°、
      幅值最大 / 最小 ≤ 1.25；s_p‖a(t)‖ ≥ 10 毫米；第 t 步没有接触（contact[t] 为假）。pos：[T+1, 3] 或 [T, 3]（用到 t+1）。"""
    a = np.clip(np.asarray(actions, dtype=np.float64)[:, :3], -1, 1)
    pos = np.asarray(pos, dtype=np.float64)
    z_g = pos[t_c, 2]
    ts, an, ap = [], [], []
    for t in range(1, min(t_c, len(pos) - 1, len(a) - 1)):
        if pos[t, 2] - z_g < cond["above_grasp"] or contact[t]:
            continue
        tri = a[t - 1:t + 2]
        nrm = np.linalg.norm(tri, axis=1)
        if nrm.min() <= 0 or nrm.max() / nrm.min() > cond["max_ratio"] or S_P * nrm[1] < cond["min_disp"]:
            continue
        u = tri / nrm[:, None]
        ang = np.degrees(np.arccos(np.clip([u[0] @ u[1], u[1] @ u[2], u[0] @ u[2]], -1, 1)))
        if ang.max() > cond["max_angle_deg"]:
            continue
        dp = pos[t + 1] - pos[t]
        ts.append(t)
        an.append(float(np.linalg.norm(dp) / (S_P * nrm[1])))
        ap.append(float(dp @ a[t] / (S_P * nrm[1] ** 2)))
    return ts, np.array(an), np.array(ap)


def orig_grasp_frames(eef_pos, eef_quat, obj_pos, obj_quat, C):
    """原始示教（提取文件的状态帧）的 (p_eo, R_eo)：TCP 朝向 = R(eef_quat) · C，四元数都是 xyzw。"""
    R_e = np.stack([quat_to_mat(q) @ C for q in eef_quat])
    R_o = np.stack([quat_to_mat(q) for q in obj_quat])
    p_eo = np.einsum("tji,tj->ti", R_e, np.asarray(obj_pos) - np.asarray(eef_pos))
    R_eo = np.einsum("tji,tjk->tik", R_e, R_o)
    return p_eo, R_eo


def faithful(success, dp, dr, dp_orig, dr_orig, delta_p=DELTA_P, delta_r=DELTA_R):
    return bool(success) and dp <= dp_orig + delta_p and dr <= dr_orig + delta_r


def drift(p_eo, R_eo, t_lift, L):
    """[t_lift, t_lift + L) 上的 (D_p, D_R)；帧不够时用到末尾为止。"""
    return stability(p_eo, R_eo, t_lift, min(L, len(p_eo) - t_lift))


# ======================================================================
# P4（有限规模试生成）用到的整理
# ======================================================================
def valid_grasp(rec, step, obj, support, lift=0.02):
    """有效抓取（P4）：同一个子步里两指都接触被操作物体，物体不再接触第 0 个重放步时的支撑面（support：那时与它接触的
    非机器人类别，桌面或其他物体、设施），且物体比第 0 个重放步升高 ≥ lift。只看重放的子步。→ (是否建立, 第一次满足的重放步或 None)。"""
    names = rec["classes"]
    cc, sub = rec["contact_class"], rec["contact_sub"]
    n = len(rec["meta"])
    o, fl, fr = names.index(obj), names.index("finger_l"), names.index("finger_r")

    def rows_with(others):
        m = np.zeros(n, bool)
        if others:
            sel = ((cc[:, 0] == o) & np.isin(cc[:, 1], others)) | ((cc[:, 1] == o) & np.isin(cc[:, 0], others))
            m[sub[sel]] = True
        return m
    i = OBJECTS.index(obj)
    first = np.where((step >= 0) & (rec["meta"][:, 1] == 0))[0][0]
    z = rec["obj_pos"][:, i, 2]
    ok = (step >= 0) & rows_with([fl]) & rows_with([fr]) & ~rows_with([names.index(c) for c in support]) & (z >= z[first] + lift)
    idx = np.where(ok)[0]
    return bool(len(idx)), (int(step[idx[0]]) if len(idx) else None)


def finger_rows(rec, cat_map):
    """手指与非机器人接触的行 → (选中的行 [M] bool, 每行的五类下标 [M])。"""
    cc = rec["contact_class"]
    fin = [rec["classes"].index(c) for c in FINGERS]
    is_f = np.isin(cc, fin)
    other = np.where(is_f[:, 0], cc[:, 1], cc[:, 0])
    cat = cat_map[other]
    return (is_f[:, 0] | is_f[:, 1]) & (cat >= 0), cat


def step_category_max(rec, step, cat_map, T):
    """手指穿透按五类、按重放步取最大（500 Hz：一步的 25 个子步）→ (重放 [T, 5]，落稳阶段 [5])。"""
    sel, cat = finger_rows(rec, cat_map)
    sub, depth = rec["contact_sub"], rec["contact_depth"]
    out, settle = np.zeros((T, len(CATS))), np.zeros(len(CATS))
    st = step[sub]
    m = sel & (st >= 0) & (st < T)
    np.maximum.at(out, (st[m], cat[m]), depth[m])
    m = sel & (rec["meta"][sub, 2] == 2)
    np.maximum.at(settle, cat[m], depth[m])
    return out, settle


def deep_penetrations(rec, step, cat_map, thresh=0.005):
    """手指穿透 > thresh 的接触（全部子步，含落稳），按五类 → {类: {"max_depth", "max_force"（法向力，记录器开了 forces 时），
    "longest_ms"（连续子步的最长持续时间）, "first_step"（第一次出现的重放步；落稳阶段为负的子步行号无意义，记 None）}}。"""
    sel, cat = finger_rows(rec, cat_map)
    sub, depth = rec["contact_sub"], rec["contact_depth"]
    force = rec.get("contact_force")
    out = {}
    for k, c in enumerate(CATS):
        s = sel & (cat == k) & (depth > thresh)
        if not s.any():
            continue
        rows = np.unique(sub[s])
        run = best = 1
        for a, b in zip(rows, rows[1:]):
            run = run + 1 if b == a + 1 else 1
            best = max(best, run)
        f = None if force is None else force[s]
        st = int(step[rows[0]])
        out[c] = {"max_depth": float(depth[s].max()), "max_force": float(np.nanmax(f)) if f is not None and np.isfinite(f).any() else None,
                  "longest_ms": 2 * best, "first_step": st if st >= 0 else None}
    return out
