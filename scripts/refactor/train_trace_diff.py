"""对比两次训练冒烟（scripts/refactor/train_smoke.sh）的记录：归一化缓冲区、逐步 loss、验证 loss、最终权重摘要。

    python scripts/refactor/train_trace_diff.py <参考目录> <新目录>                      # 默认要求逐位相同
    python scripts/refactor/train_trace_diff.py <参考目录> <新目录> --rtol 1e-6 --atol 1e-8   # 容差比较（loss 与验证 loss）

每个目录里找 train_*.jsonl（train_libero.py --loss_trace 写的）。缓冲区永远要求逐位相同（它们只来自数据）；
loss 默认逐位相同，给了容差时按 |a - b| <= atol + rtol·|b| 判断；最终权重摘要只在逐位模式下要求相同。
报告：第一处不同的步、最大绝对差与相对差。全部通过时退出码 0。
"""
import argparse, glob, json, os, sys


def load(path):
    rows = [json.loads(line) for line in open(path)]
    assert "buffers" in rows[0] and "final" in rows[-1], f"{path} 不完整"
    return rows[0]["buffers"], [r["loss"] for r in rows[1:-1]], rows[-1]["final"]


def close(a, b, rtol, atol):
    return a == b if rtol == 0 and atol == 0 else abs(a - b) <= atol + rtol * abs(b)


def compare(ref, new, rtol, atol):
    """→ (是否通过, 说明行)。"""
    (rb, rl, rf), (nb, nl, nf) = load(ref), load(new)
    msgs, ok = [], True
    if sorted(rb) != sorted(nb):
        return False, [f"缓冲区的名字不同：{sorted(rb)} 对 {sorted(nb)}"]
    bad = [k for k in sorted(rb) if rb[k] != nb[k]]
    ok &= not bad
    msgs.append(f"归一化缓冲区 {len(rb)} 个：" + ("全部逐位相同" if not bad else f"不同 {bad}"))
    if len(rl) != len(nl):
        return False, msgs + [f"步数不同：参考 {len(rl)}，新的 {len(nl)}"]
    diffs = [(i, abs(a - b), abs(a - b) / max(abs(a), 1e-30)) for i, (a, b) in enumerate(zip(nl, rl)) if a != b]
    fail = [i for i, (a, b) in enumerate(zip(nl, rl)) if not close(a, b, rtol, atol)]
    ok &= not fail
    if not diffs:
        msgs.append(f"逐步 loss {len(rl)} 步：全部逐位相同")
    else:
        mx_abs, mx_rel = max(d[1] for d in diffs), max(d[2] for d in diffs)
        msgs.append(f"逐步 loss {len(rl)} 步：{len(diffs)} 步不逐位相同（第一处在第 {diffs[0][0] + 1} 步），"
                    f"最大绝对差 {mx_abs:.3e}、相对差 {mx_rel:.3e}；" +
                    (f"超出容差 {len(fail)} 步（第一处第 {fail[0] + 1} 步）" if fail else "都在容差内"))
    vok = close(nf["val"], rf["val"], rtol, atol)
    ok &= vok
    msgs.append(f"验证 loss：参考 {rf['val']!r}，新的 {nf['val']!r}" + ("" if vok else "（不同）"))
    same_w = nf["policy"] == rf["policy"] and nf["ema"] == rf["ema"]
    if rtol == 0 and atol == 0:
        ok &= same_w
    msgs.append("最终权重摘要（policy、EMA）：" + ("相同" if same_w else f"不同（参考 {rf['policy']}/{rf['ema']}，新的 {nf['policy']}/{nf['ema']}）"))
    return ok, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--rtol", type=float, default=0.0)
    ap.add_argument("--atol", type=float, default=0.0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.ref, "train_*.jsonl")))
    assert files, f"{args.ref} 里没有 train_*.jsonl"
    ok_all = True
    for f in files:
        ok, msgs = compare(f, os.path.join(args.new, os.path.basename(f)), args.rtol, args.atol)
        ok_all &= ok
        print(f"{'通过' if ok else '不通过'}  {os.path.basename(f)}")
        for m in msgs:
            print(f"  {m}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
