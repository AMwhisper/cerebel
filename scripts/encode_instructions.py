"""预先计算原子指令的 CLIP 文本编码，训练时直接查表，不增加训练开销。

    python scripts/encode_instructions.py

输出 data/cerebel/instruction_embeddings.pt：
    {"model": 模型名,
     "train": {指令文本: [512] 向量},              # 训练用的 11 条原子指令
     "paraphrase": {指令文本: [(改写文本, [512] 向量), ...]},   # 同义改写，只用于测试，不参与训练
     "names": {名字: [512] 向量}}                  # objects / sites 元素的名字（--object_names 时拼进元素）

同时做两项检查：
  1. 11 条指令之间的余弦相似度：如果两条意思不同的指令向量几乎一样，策略就很难区分它们
  2. 每条同义改写在 11 条指令中的"最近邻"是不是它本来对应的那一条：
     这是零成本的语言泛化预检——如果 CLIP 本身就分不清，训练出来的策略也不可能听懂改写
"""
import argparse
from pathlib import Path

import h5py
import torch
from transformers import CLIPModel, CLIPTokenizer

from cerebel.config import Config
from cerebel.envs.libero.specs import COMPOSITE_TASK, SPLIT_INSTRUCTIONS
from cerebel.obs.libero_goal import OBJECT_NAMES, SITE_NAMES

# 同义改写：只用于以后的语言泛化测试，绝不能混进训练数据
PARAPHRASES = {
    "open the middle drawer of the cabinet": ["slide out the middle drawer of the cabinet",
                                              "pull the cabinet's middle drawer open"],
    "put the bowl on the stove": ["place the bowl onto the stove",
                                  "move the black bowl to the stove"],
    "put the wine bottle on top of the cabinet": ["place the bottle of wine on the cabinet top",
                                                  "move the wine bottle onto the cabinet"],
    "open the top drawer of the cabinet": ["pull open the uppermost drawer",
                                           "open the cabinet's top drawer"],
    "put the bowl in the top drawer of the cabinet": ["place the bowl inside the top drawer",
                                                      "drop the bowl into the upper drawer"],
    "put the bowl on top of the cabinet": ["place the bowl on the cabinet top",
                                           "set the bowl on top of the cabinet"],
    "push the plate to the front of the stove": ["slide the plate in front of the stove",
                                                 "move the plate toward the front of the stove"],
    "put the cream cheese in the bowl": ["place the cream cheese into the bowl",
                                         "drop the cheese in the bowl"],
    "turn on the stove": ["switch the stove on", "start the stove"],
    "put the bowl on the plate": ["place the bowl onto the plate",
                                  "set the bowl on top of the plate"],
    "put the wine bottle on the rack": ["place the wine bottle on the wine rack",
                                        "rack the wine bottle"],
}


def training_instructions(cfg: Config):
    """训练用的原子指令：9 个原本就是原子的任务 + 任务 3 拆出来的 2 条，和 data/libero_goal.py 保持一致。"""
    with h5py.File(cfg.states_path, "r") as f:
        tasks = sorted(f.keys(), key=lambda k: f[k].attrs["task_id"])
        texts = []
        for t in tasks:
            if t == COMPOSITE_TASK:
                texts += list(SPLIT_INSTRUCTIONS)
            else:
                texts.append(str(f[t].attrs["language"]))
    return texts


@torch.no_grad()
def encode(texts, tok, model):
    """文本 → L2 归一化的 512 维 CLIP 文本向量。"""
    inputs = tok(texts, padding=True, truncation=True, return_tensors="pt")
    out = model.get_text_features(**inputs)
    emb = out if torch.is_tensor(out) else out.pooler_output     # 兼容不同版本 transformers 的返回类型
    return emb / emb.norm(dim=-1, keepdim=True)                  # 单位向量：点积就是余弦相似度


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = Config()
    out_path = Path(args.out) if args.out else Path(cfg.states_path).parent / "instruction_embeddings.pt"
    tok = CLIPTokenizer.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).eval()

    texts = training_instructions(cfg)
    missing = [t for t in texts if t not in PARAPHRASES]
    assert not missing, f"这些指令没有同义改写：{missing}"
    E = encode(texts, tok, model)                                    # [11, 512]

    # ---- 检查 1：训练指令之间有多相似 ----
    sim = E @ E.T                                                    # 余弦相似度矩阵 [11, 11]
    off = sim.clone()
    off.fill_diagonal_(-1)
    i, j = divmod(int(off.argmax()), len(texts))
    print(f"11 条指令两两之间的余弦相似度：最低 {sim[off > -1].min():.3f}，最高 {off.max():.3f}")
    print(f"  最相似的一对：\n    「{texts[i]}」\n    「{texts[j]}」")

    # ---- 检查 2：同义改写的最近邻是否正确 ----
    para_store, n_ok, n_all = {}, 0, 0
    print("\n同义改写的最近邻（✗ 表示 CLIP 把它认成了别的指令）：")
    for k, canon in enumerate(texts):
        P = encode(PARAPHRASES[canon], tok, model)                   # [2, 512]
        para_store[canon] = [(p, P[m]) for m, p in enumerate(PARAPHRASES[canon])]
        nearest = (P @ E.T).argmax(dim=1)                            # 每条改写最接近哪条训练指令
        for m, p in enumerate(PARAPHRASES[canon]):
            ok = int(nearest[m]) == k
            n_ok, n_all = n_ok + ok, n_all + 1
            if not ok:
                print(f"  ✗ 「{p}」→ 被认成「{texts[int(nearest[m])]}」，应为「{canon}」")
    print(f"  最近邻正确：{n_ok}/{n_all}")

    # ---- 物体 / 标记点的名字：同一个模型、同样的归一化 ----
    names = list(OBJECT_NAMES) + list(SITE_NAMES)
    N = encode(names, tok, model)                                    # [11, 512]
    nsim = N @ N.T
    nsim.fill_diagonal_(-1)
    a, b = divmod(int(nsim.argmax()), len(names))
    print(f"\n{len(names)} 个元素名字两两之间最相似的一对：「{names[a]}」与「{names[b]}」（{nsim.max():.3f}）")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model,
                "train": {t: E[k] for k, t in enumerate(texts)},
                "paraphrase": para_store,
                "names": {n: N[k] for k, n in enumerate(names)}}, out_path)
    print(f"\n已保存到 {out_path}")


if __name__ == "__main__":
    main()
