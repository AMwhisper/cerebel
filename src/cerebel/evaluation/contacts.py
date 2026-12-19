"""接触记录的整理：逐步记录的机械臂–设施接触 → 每个设施第一次接触；早接触的门槛。由 scripts/route_metrics.py 移来。"""
EARLY = 50                                                          # 早接触：策略开始后不到 50 步就碰到柜子


def part(label):
    """接触标签 → 部件（刚体名，把手另标）："wooden_cabinet_1_cabinet_top:wooden_cabinet_1_g18(把手)" → "…cabinet_top(把手)"。"""
    return label.split(":")[0] + ("(把手)" if label.endswith("(把手)") else "")


def first_contacts(contacts, fixture_of_label, since=None, actor=None):
    """逐步接触记录 → 每个设施第一次接触：{"step", "actor", "parts"（那一步接触的部件）, "steps"（从那一步起连续接触的步数）}。

    contacts：[[步, 阶段, 执行者, [标签...]], ...]（只有有接触的步）；since / actor：只看这一步之后 / 这个执行者的接触。
    """
    out = {}
    rows = [c for c in contacts if (since is None or c[0] > since) and (actor is None or c[2] == actor)]
    for fx in sorted({fixture_of_label(l) for c in rows for l in c[3]}):
        hit = [c for c in rows if any(fixture_of_label(l) == fx for l in c[3])]
        s0 = hit[0][0]
        steps = {c[0] for c in hit}
        n = 0
        while s0 + n in steps:
            n += 1
        out[fx] = {"step": s0, "actor": hit[0][2], "parts": sorted({part(l) for l in hit[0][3] if fixture_of_label(l) == fx}),
                   "steps": n}
    return out
