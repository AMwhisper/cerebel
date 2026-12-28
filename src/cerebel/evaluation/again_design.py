"""半路又挪（P）：设计稿（docs/gen2/again.md 前半）和登记里写死的数、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和旧记录里推，见 again_stats.py。

两支：更新 again = 每一步重新量（again.py 的 Follow）；冻结 walk = 边走边对（N）原样。场景都是原位，种子、起点、设施、噪声照 N 的原位同编号。
  plain  冻结，什么都不滑，原位四条各前 10 个，40 局；应当和 N 的原位整局逐位相同
  still  更新，什么都不滑，原位四条各前 100 个，400 局；没有重新认过的，应当和 N 的原位逐位相同
  main   去抓，走完第 10 步起滑（#1、#2、#7）；拿起来就滑（#7、#9）。更新各 400 个，冻结各 200 个
  late   去抓第 15、20 步，拿起来再过 5、10 步；两支各 200 个
每一项照 J 的 align_design.task，另加 slide（滑哪样：要抓的 thing、目的地 goal、不滑 None）和 after（第几步以后起滑；拿着走的从拿起来那一步数）。唯一的键是"批/文件名"。
滑的向量是 N 同布局、同指令、同编号那一局挪的那一段；N 摆不成的编号，两支都不跑。
"""
from cerebel.evaluation import align_design as ad
from cerebel.evaluation.align_design import GOAL, HERE, INSTR, THING

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/again.md", "a46fe3661ee4c48ee242476194f68c4cbc41790c9fb4f905b1f803d8bf7a3cbc", 15489
OUT, N, J = "runs/gen2_again", "runs/gen2_walk", "runs/gen2_align"
SEALS = {"runs/gen2_again_seal_walk.sha256": (3616, "4a837a2787b42029099c4bf32eebf18caafaab10ad8fba6e88feafdf3a0503b0"), "runs/gen2_again_seal_align.sha256": (1016, "fc9a454f4f2861aac6cd00d1a449bba251f9493608577575f804628530f5fb27"),
         "runs/gen2_align_seal.sha256": (6253, "27d1e47f49f684712f99938acf16cc2585f6a47566477583942f70ce3b9433f9")}      # 旧记录的封存清单：几个文件，清单自己的
BATCHES = ("plain", "still", "main", "late")
AGAIN, WALK = "again", "walk"
NEAR, NEXT, DEAD = 0.150, 0.100, 0.001                              # 手离要抓的、拿着的离目的地，不到几米就不再量；动了几米以上才算动
PIECES = 10                                                         # 一段路分几步滑完
CELLS = tuple((a, k) for a in (THING, GOAL) for k in ad.WHO[a])     # 五格
FIRST, LATER = {THING: 10, GOAL: 0}, {THING: (15, 20), GOAL: (5, 10)}
PLAIN, STILL = 10, 100
LOST = {(THING, 1): (112, 145, 371)}                                # N 摆不成的
TAG = {THING: "grab", GOAL: "carry"}


def task(k, e, way, slide=None, after=None):
    t = ad.task(HERE, way, k, e)
    return t | {"slide": slide, "after": after} | ({} if slide is None else {"file": f"steps/{TAG[slide]}{after:02d}_{way}_i{k:02d}_ep{e:03d}.npz"})


def tasks(name):
    if name == "plain":
        return [task(k, e, WALK) for k in INSTR for e in range(PLAIN)]
    if name == "still":
        return [task(k, e, AGAIN) for k in INSTR for e in range(STILL)]
    if name in ("main", "late"):
        return [task(k, e, way, a, t) for a, k in CELLS for t in ((FIRST[a],) if name == "main" else LATER[a]) for way in (AGAIN, WALK) for e in range(ad.MANY if (name, way) == ("main", AGAIN) else ad.FEW) if e not in LOST.get((a, k), ())]
    raise KeyError(name)


def source(t, root=N):
    """滑的向量从哪一局读：N 同布局、同指令、同编号的边走边对。"""
    return f"{root}/walk/steps/{t['slide']}_{WALK}_i{t['instr']:02d}_ep{t['episode']:03d}.npz"


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"plain": 40, "still": 400, "main": 2995, "late": 3992} and len({f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}) == 7427, n
    print(n)
