"""把"放完先抬手"写进流程：新旧记录从头到尾逐位比（只比两边都有的列），另核只有一边有的列恰好是说好的那几个。只用 numpy，不导入 runtime。

逐位 = dtype、形状、字节都相同。接触按刚体名比（两个进程里刚体表的先后可能不同）。meta 里两边都有的项都比，除了：
  来源     提交号、批次名、分组、文件名、进程号、耗时
  照卡片   与明说的旧记录比时，另除去 card、events、commands、trace：上层看到的事和说的话本来就不同，中间层报过的事（marks）照样比
"""
import numpy as np

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.pickwait_design import PICK, STOVE
from cerebel.evaluation.redirect_design import TEXT

SOURCE = {"git_commit", "git_dirty", "batch", "group", "file", "pid", "seconds"}
TALK = {"card", "events", "commands", "trace"}
CONTACT = {"contact_bodies", "contact_class", "contact_mask"}
ARM = {"cap_q", "cap_goal_ori", "cap_ee_ori", "cap_limit", "cap_contact_step", "cap_contact_body", "cap_contact_force", "cap_contact_subs", "cap_bodies"}
CARD = {"card_log", "issued", "memory", "memory_same"}
ON = ("on", "on_card")
NEW_ONLY = {"on": {"lift"}, "on_card": {"lift"}}                    # 只有新记录有的列
OLD_ONLY = {a: {"away"} | ARM for a in ON}                          # 只有旧记录有的列：抬的第几步原来叫 away，另有手臂记录
NEW_META = {"on": {"lifts", "lift_off"}, "on_card": {"lifts", "lift_off"} | CARD}
OLD_META = {a: {"inserts"} for a in ON}


def compare(new, old, arm):
    """→ (比过的步数, 比过的列数, 比过的 meta 项数, 不同的项)。"""
    m, o, T = new["meta"], old["meta"], len(new["action_cmd"])
    a, b, x, y = set(new) - {"meta"}, set(old) - {"meta"}, set(m) - {"arm", "old"}, set(o)
    d = [f"只有一边有的列 {sorted(got ^ want)}" for got, want in ((a - b, NEW_ONLY.get(arm, set())), (b - a, OLD_ONLY.get(arm, set()))) if got != want]
    d += [f"只有一边有的 meta {sorted(got ^ want)}" for got, want in ((x - y, NEW_META.get(arm, set())), (y - x, OLD_META.get(arm, set()))) if got != want]
    cols, keys = sorted((a & b) - CONTACT), sorted((x & y) - SOURCE - (TALK if arm == "on_card" else set()))
    d += [k for k in cols if not hs.same(new[k], old[k])]
    d += [] if hs.contacts(new, T) == hs.contacts(old, len(old["action_cmd"])) else ["接触"]
    d += [f"meta.{k}" for k in keys if m[k] != o[k]]
    if arm in ON and not d:
        d += [] if hs.same(new["lift"], old["away"]) else ["抬的步"]
        d += [] if m["lifts"] == o["inserts"] else ["抬的起点、净升高"]
    return T, len(cols) + 1, len(keys), d                           # 接触的三列合起来算一项


def card_faults(m, sha, teacher):
    """照卡片的一个回合：读的就是教的那一份，前后没变，教和用是两个进程，下达的先后对。sha、teacher：教的时候记下的校验值和进程号。"""
    said, n = [x[1] for x in m["issued"]], len([c for c in m["commands"] if c["kind"] == "instruct"])
    bad = [] if m["memory"] == sha and m["memory_same"] and m["pid"] != teacher else ["记忆文件的校验值，或教和用是同一个进程"]
    return bad + ([] if said == [PICK, TEXT[m["target"]], STOVE][:len(said)] and n == min(len(said), 2) else ["下达的先后"])


def as_e(rec):
    """打开抬手的一个新记录 → E 的列名，好用 retreat_stats 离线重算（手臂记录没有录，除关节角外填 0，不能当数据用）。"""
    T = len(rec["action_cmd"])
    return {**{k: v for k, v in rec.items() if k != "lift"}, "away": rec["lift"], "cap_q": rec["flat"][:-1, 1:8].copy(), "cap_goal_ori": np.zeros((T, 3, 3)), "cap_ee_ori": np.zeros((T, 3, 3)), "cap_limit": np.zeros((T, 2, 2)), "meta": dict(rec["meta"], way="retreat", inserts=rec["meta"]["lifts"])}


if __name__ == "__main__":
    r = {"action_cmd": np.zeros((3, 7)), "contact_mask": np.zeros((3, 1)), "contact_bodies": np.array(["a"]), "contact_class": np.array(["b"]), "meta": {"seed": 1, "pid": 2}}
    s = dict(r, action_cmd=np.zeros((3, 7)), meta={"seed": 1, "pid": 3})
    assert compare(r, s, "off") == (3, 2, 1, [])
    s["action_cmd"][1, 1] = -0.0
    assert compare(r, s, "off")[3] == ["action_cmd"]
    print("逐位比较自检通过")
