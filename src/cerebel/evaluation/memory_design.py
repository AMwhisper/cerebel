"""教一次，留得住：设计稿（docs/gen2/skill_memory.md）里写死的数和三关的清单。只用标准库。

甲（A）：先把碗放到炉子上，再开炉子。乙（B）：先开炉子，再放碗。回合 i：种子 81000 + i，起点 i % 50，都用 #1 任务的场景。
清单里每个回合的 against 是拿来逐位比较的脚本顺序；system 是 systems/ 下的哪一套记忆（AB = 甲的口令文件 + 乙的卡片）。
"""
DESIGN = "docs/gen2/skill_memory.md"
DESIGN_SHA256, DESIGN_BYTES = "d8f96f988b145d4ec8bc4060e8eb2c2b08df67b375635ce00af5de29116736d2", 13283
BOWL, STOVE = "put the bowl on the stove", "turn on the stove"
SAY = {BOWL: "把碗放到炉子上", STOVE: "打开炉子"}
ORDER = {"A": (BOWL, STOVE), "B": (STOVE, BOWL)}
NAMES = {"A": "甲", "B": "乙"}
OTHER = {"A": "B", "B": "A"}
PHRASE, SKILL = "瓦帕", "rule-1"
SCENE, OLD_SCENE = 1, 8                                             # 场景取哪条指令所属的任务：#1；旧 C2 是开炉子那个任务
SEED, N, STARTS, SHORT = 81000, 200, 50, 50
HOLD, MAX_STEPS, LOST = 10, 300, 10                                 # 谓词连续几步算完成；每句最多几步；盯着的连续几步不成立算丢
GATE = 170                                                          # 第二关：甲、乙各自至少做对几个
CI_SEED, DRAWS = 20261228, 10_000
SYSTEMS = {"A": ("A", "A"), "B": ("B", "B"), "AB": ("A", "B"), "BA": ("B", "A")}      # 名字 → (口令文件是谁的, 卡片是谁的)
OLD = {"episode": 48, "seed": 8048, "file": "runs/libero/names_aug_objaug/chain_C2_ep0100_n50_s0_report_repo_hold10/results.json",
       "done1": 82, "reposition": 151, "end": 245, "stop": 105}     # 旧任务链 C2 的 48 号；stop 是按旧记录推算的


def _task(group, name, ep, order, system=None, say=(), scene=SCENE, seed=None):
    return {"group": group, "episode": ep, "start": ep % STARTS, "seed": SEED + ep if seed is None else seed, "scene": scene, "against": order,
            "system": system, "say": [list(x) for x in say], "file": f"{group}/{name}_ep{ep:03d}.npz"}


def tasks(batch):
    """script：第二关的明说脚本 400 回合；old：48 号用脚本重录 1 回合；memory：第三关的 601 回合。"""
    if batch == "script":
        return [_task("steps", o, ep, o) for o in ORDER for ep in range(N)]
    if batch == "old":
        return [_task("steps", "old", OLD["episode"], "B", scene=OLD_SCENE, seed=OLD["seed"])]
    if batch != "memory":
        raise KeyError(batch)
    say = ("say", PHRASE)
    out = [_task("mem", s, ep, s, s, [say]) for s in ORDER for ep in range(N)]
    out += [_task("swap", s, ep, SYSTEMS[s][1], s, [say]) for s in ("AB", "BA") for ep in range(SHORT)]
    # 先用原子指令做好系统自己的第二件，再说口令：应当跳过它，只做另一件，与另一种顺序的脚本相同
    out += [_task("pre", s, ep, OTHER[s], s, [("atom", ORDER[s][1]), say]) for s in ORDER for ep in range(SHORT)]
    return out + [_task("lost", "B", OLD["episode"], "B", "B", [say], scene=OLD_SCENE, seed=OLD["seed"])]


if __name__ == "__main__":
    for b in ("script", "old", "memory"):
        print(b, len(tasks(b)))
