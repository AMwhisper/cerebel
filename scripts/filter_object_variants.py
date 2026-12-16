"""从物体变体文件里删掉一类变体（留一法用），其余变体原样复制（逐个相同），不重新生成。

    python scripts/filter_object_variants.py --out data/cerebel/libero_goal_states_objaug_loo_combo.hdf5 \\
        --instructions "open the middle drawer of the cabinet"          # LOO-组合：只删"打开中层抽屉"片段里的这类变体
    python scripts/filter_object_variants.py --out data/cerebel/libero_goal_states_objaug_loo_state.hdf5   # LOO-状态：全部指令都删

被删的一类（默认 = "酒瓶在酒架上"）：变体的物体是 --object，支撑集里有 --support 的刚体（支撑标签"设施名:刚体名"），
且放稳后高度 > --min_height（米）。S1、S2 一视同仁。--instructions 不给 = 全部指令。
复制用 h5py 的 copy（数据集与属性逐位相同），变体名不变（中间可能有空号，load_variants 按编号排序，不受影响）；
片段组的 n_variants 改成剩下的个数；文件属性加上来源与过滤条件。完成后逐个核对剩下的变体与源文件相同，并按指令统计。
"""
import argparse
import json
import os
from collections import Counter

import h5py
import numpy as np

from cerebel.config import ROOT

SRC = ROOT / "data/cerebel/libero_goal_states_objaug.hdf5"


def is_target(v, args):
    a = v.attrs
    return (a["object"] == args.object and float(a["height"]) > args.min_height
            and any(s.split(":")[0] == args.support for s in json.loads(a["support"])))


def count(path, args):
    """每条指令：变体总数、这类变体数。"""
    tot, hit = Counter(), Counter()
    with h5py.File(path, "r") as f:
        for task in f:
            for demo in f[task]:
                for g in f[task][demo].values():
                    for v in g.values():
                        tot[g.attrs["instruction"]] += 1
                        hit[g.attrs["instruction"]] += is_target(v, args)
    return tot, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", required=True)
    ap.add_argument("--instructions", nargs="*", default=None)      # 只在这些指令的片段里删；不给 = 全部
    ap.add_argument("--object", default="wine_bottle_1")
    ap.add_argument("--support", default="wine_rack_1")
    ap.add_argument("--min_height", type=float, default=1.10)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} 已存在")
    removed = Counter()
    with h5py.File(args.src, "r") as src, h5py.File(args.out, "w") as out:
        out.attrs.update(dict(src.attrs))
        out.attrs.update(filtered_from=str(args.src), filter=json.dumps({k: v for k, v in vars(args).items() if k not in ("src", "out")}))
        for task in src:
            for demo in src[task]:
                for sname, g in src[task][demo].items():
                    text = g.attrs["instruction"]
                    dst = out.require_group(f"{task}/{demo}").create_group(sname)
                    dst.attrs.update(dict(g.attrs))
                    k = 0
                    for vname, v in g.items():
                        if (args.instructions is None or text in args.instructions) and is_target(v, args):
                            removed[text] += 1
                            continue
                        src.copy(v, dst, name=vname)
                        k += 1
                    dst.attrs["n_variants"] = k
    # 核对：剩下的变体与源文件逐个相同
    with h5py.File(args.src, "r") as src, h5py.File(args.out, "r") as out:
        n = 0
        for task in out:
            for demo in out[task]:
                for sname, g in out[task][demo].items():
                    for vname, v in g.items():
                        s = src[f"{task}/{demo}/{sname}/{vname}"]
                        assert set(v.keys()) == set(s.keys()) and all(np.array_equal(v[k][()], s[k][()]) for k in v), (task, demo, sname, vname)
                        assert all(np.array_equal(np.asarray(v.attrs[k]), np.asarray(s.attrs[k])) for k in s.attrs), (task, demo, sname, vname)
                        n += 1
    tot0, hit0 = count(args.src, args)
    tot1, hit1 = count(args.out, args)
    print(f"{args.out}：删掉 {sum(removed.values())} 个，剩 {n} 个变体（源文件 {sum(tot0.values())} 个），剩下的与源文件逐个相同")
    print("每条指令：变体数 源 → 新；这类变体数 源 → 新")
    for t in tot0:
        print(f"  {t[:45]:45s} {tot0[t]:4d} → {tot1[t]:4d}；{hit0[t]:3d} → {hit1[t]:3d}")


if __name__ == "__main__":
    main()
