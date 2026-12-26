"""停、继续、换、取消 · 甲：新旧记录逐位比（docs/gen2/stop_go.md 第 8 节第 2～4 条）。只用 numpy，不载入中间层。

逐位 = dtype、形状、字节都相同；接触按刚体名比。两边的列和记录信息的项要恰好一样，多出来的只能是说好的那几样（EXTRA）。
不比的只有来源：提交号、批次名、进程号、耗时、与哪个旧记录比。不报成功率。
"""
import copy

import numpy as np

from cerebel.evaluation import handoff_stats as hs

SOURCE = {"git_commit", "git_dirty", "batch", "seconds", "pid", "old"}
CONTACT = {"contact_bodies", "contact_class", "contact_mask"}
EXTRA = {"flow": (set(), set()), "memory": (set(), set()), "wrap": ({"pause"}, {"layer"}), "same": (set(), {"events", "layer"})}      # 批次 → 只有新记录有的（列，记录信息）
GROUPS = {"状态": lambda k: k.startswith("state_") or k == "flat", "动作": lambda k: k == "action_policy", "命令": lambda k: k == "action_cmd", "爪子内部目标": lambda k: k.startswith("gripper_action"), "采样的步": lambda k: k == "sampled"}


def compare(new, old, batch):
    """→ (比过的步数, 比过的列数, 比过的记录信息项数, 不同的项)。"""
    m, o, T, (cols, keys) = new["meta"], old["meta"], len(new["action_cmd"]), EXTRA[batch]
    a, b, x, y = set(new) - {"meta"}, set(old) - {"meta"}, set(m) - SOURCE, set(o) - SOURCE
    d = [f"只有一边有的列 {sorted((a - b) ^ cols | b - a)}"] if a - b != cols or b - a else []
    d += [f"只有一边有的记录信息 {sorted((x - y) ^ keys | y - x)}"] if x - y != keys or y - x else []
    d += [k for k in sorted((a & b) - CONTACT) if not hs.same(new[k], old[k])] + [f"meta.{k}" for k in sorted(x & y) if m[k] != o[k]]
    d += [] if hs.contacts(new, T) == hs.contacts(old, len(old["action_cmd"])) else ["接触"]
    if batch == "wrap" and (new["pause"].any() or m["layer"]):
        d.append("没有喊停，这一层却报了事，或者停过")
    return T, len((a & b) - CONTACT) + 1, len(x & y), d


def spoiled(rec, g, batch):
    """故意改坏一处 → (改坏的记录, 改了哪里)。数组改一个元素的最低一位；记录信息改一项（same 里只有新记录才有的事件不算，那本来就许不同）。"""
    info = sorted(set(rec["meta"]) - SOURCE - (EXTRA[batch][1] if batch == "same" else set()))
    r = dict(rec, meta=copy.deepcopy(rec["meta"]))
    if g.random() < 0.25:
        k = info[int(g.integers(len(info)))]
        r["meta"][k] = [r["meta"][k], "改坏"]
        return r, f"meta.{k}"
    ks = sorted(k for k in r if k != "meta" and k not in CONTACT and r[k].size and r[k].dtype.kind in "fiub")
    k = ks[int(g.integers(len(ks)))]
    v = r[k] = r[k].copy()
    raw = v.reshape(-1).view(np.uint8)
    i = int(g.integers(v.size)) * v.itemsize                        # 小端：第一个字节是最低位
    raw[i] ^= 1
    return r, k


def tally(new, batch):
    """这一对记录里，设计点名的几样各比了多少个数。"""
    n = {name: int(sum(v.size for k, v in new.items() if k != "meta" and pick(k))) for name, pick in GROUPS.items()}
    return {**n, "随机流": len(new["meta"].get("samples") or [])}


if __name__ == "__main__":
    r = {"action_cmd": np.zeros((3, 7)), "sampled": np.zeros(3, bool), "contact_mask": np.zeros((3, 1), np.uint32), "contact_bodies": np.array(["a"]), "contact_class": np.array(["b"]), "meta": {"seed": 1, "pid": 2, "steps": 3}}
    s = dict(r, meta={"seed": 1, "pid": 3, "steps": 3})
    assert compare(r, s, "flow") == (3, 3, 2, [])
    G = np.random.default_rng(0)
    assert all(compare(spoiled(r, G, "flow")[0], s, "flow")[3] for _ in range(200))
    print("逐位比较自检通过")
