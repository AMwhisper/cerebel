"""该跳过哪件、第几步停、为什么停：从明说脚本的逐步记录独立推算（设计见 docs/gen2/skill_memory.md 第 2 关末段）。

不导入执行器，也不读执行器的任何决定（tests/test_layering.py 核对）：输入只有脚本那一回合的逐步谓词、下达过的原子指令和哪些步在移位，
按设计第 3 节的先后重算。只用 numpy 和写死的数。

    e = derive((第一件, 第二件), {指令: 谓词 [T]}, [[步, 指令], ...], 移位 [T])
      stop   第几步停（从 1 数，执行完这一步就停）；why：done / not_true / lost / timeout；which：哪几件
      done   {指令: 报完成的步}；issued  [[步, 指令], ...] 该下达的原子指令
    e = with_first_done(e)      # 第一件是口令之前就用原子指令做的：口令在它报完成的那一步说，应当跳过它；没做好就轮不到说口令
"""
import numpy as np

from cerebel.evaluation.memory_design import HOLD, LOST, MAX_STEPS


def derive(order, pred, issued, moving, max_steps=MAX_STEPS):
    first, second = order
    T = len(moving)
    if not (len(pred[first]) == len(pred[second]) == T):
        raise ValueError("谓词的长度不同")
    issued = [[int(s), str(t)] for s, t in issued]
    if issued[0] != [0, first] or len(issued) > 2:
        raise ValueError(f"脚本下达的指令不是预想的：{issued}")
    out = {"done": {}, "issued": [[0, first]], "stop": None, "why": None, "which": []}

    def end(t, why, which):
        out.update(stop=t, why=why, which=list(which))
        return out

    # 第一件：回合的第一条指令，不移位
    run = r = 0
    for t in range(1, T + 1):
        if moving[t - 1]:
            raise ValueError(f"第一件还没做完就在移位：第 {t} 步")
        run = run + 1 if pred[first][t - 1] else 0
        if run == HOLD:
            r = t
            break
        if t == max_steps:
            return end(t, "timeout", [first])
    if not r:
        raise ValueError("脚本在第一件报完成或超时之前就结束了")
    if len(issued) != 2 or issued[1] != [r, second]:
        raise ValueError(f"脚本换指令的步与推出来的 {r} 不同：{issued}")
    out["done"][first] = r
    out["issued"].append([r, second])
    # 第二件：移位的步不查完成、不计步数；第一件从下一步起一直盯着，移位时也查
    run = used = gone = 0
    for t in range(r + 1, T + 1):
        gone = 0 if pred[first][t - 1] else gone + 1
        if not moving[t - 1]:
            used += 1
            run = run + 1 if pred[second][t - 1] else 0
        done = not moving[t - 1] and run == HOLD
        if gone >= LOST:                                            # 先看丢没丢
            return end(t, "lost", [first])
        if done:
            out["done"][second] = t
            off = [x for x in order if not pred[x][t - 1]]
            return end(t, "not_true" if off else "done", off)
        if used == max_steps:
            return end(t, "timeout", [second])
    raise ValueError("脚本在该停之前就结束了")


def with_first_done(e):
    """口令之前先用原子指令做第一件的那种回合：→ 同样的停点，另加 skipped 和说没说口令。"""
    said = len(e["issued"]) == 2
    return dict(e, said=said, skipped=[e["issued"][0][1]] if said else [])


def plain(e):
    """一开始就说口令：没有可跳过的。"""
    return dict(e, said=True, skipped=[])


def from_record(rec, order):
    """脚本的一个记录（npz 读成的字典，meta 已解析）→ derive 的结果。只取逐步谓词、原子指令和移位标记。"""
    from cerebel.evaluation.memory_design import BOWL, STOVE
    return derive(order, {BOWL: np.asarray(rec["pred_bowl"], bool), STOVE: np.asarray(rec["pred_stove"], bool)},
                  [x[:2] for x in rec["meta"]["atoms"]], np.asarray(rec["actor"]) == 1)


if __name__ == "__main__":
    a, b = np.zeros(60, bool), np.zeros(60, bool)
    a[5:], b[30:] = True, True                                      # 第一件第 6 步起成立 → 第 15 步报完成；第二件第 31 步起 → 第 40 步
    m = np.zeros(60, bool)
    m[15:20] = True
    e = derive(("x", "y"), {"x": a, "y": b}, [[0, "x"], [15, "y"]], m)
    assert (e["stop"], e["why"]) == (40, "done"), e
    a[17:] = False                                                  # 移位途中丢了：第 18 步起不成立 → 第 27 步
    e = derive(("x", "y"), {"x": a, "y": b}, [[0, "x"], [15, "y"]], m)
    assert (e["stop"], e["why"], e["which"]) == (27, "lost", ["x"]), e
    print("推算自检通过")
