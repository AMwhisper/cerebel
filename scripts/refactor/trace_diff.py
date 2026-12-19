"""对比两份逐步摘要（CEREBEL_TRACE 写的文件），核对重构前后每一步的动作和状态是否逐位相同。

    CEREBEL_TRACE=/tmp/a.trace python -u scripts/run_chain.py ...    # 写摘要（LiberoGoalScene 的 reset / step）
    python scripts/refactor/trace_diff.py <参考.trace> <新.trace> [...更多对]    # 逐对比较；全部相同时退出码 0

摘要文件每行一条：
  reset seed=<种子> fixtures=<0/1> <状态摘要>      回合开始（落稳之后的状态）
  step <动作摘要> <状态摘要>                       每一步：送进环境的动作（float64）和之后读出的状态
摘要 = sha256 的前 16 位，dtype、形状和字节都算进去（envs/libero/scene.py 的 digest）。
报告第一处不同：第几个回合（从 0 数）、回合内第几步、是动作还是状态不同。
"""
import sys


def episodes(path):
    """→ [[行, ...], ...]：按 reset 行切成回合（reset 行是每个回合的第一行）。"""
    eps = []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("reset"):
            eps.append([line])
        elif line.startswith("step"):
            assert eps, f"{path}：第一个 reset 之前出现了 step"
            eps[-1].append(line)
        elif line:
            raise ValueError(f"{path}：不认识的行 {line!r}")
    return eps


def compare(ref_path, new_path):
    """→ (是否相同, 说明)。"""
    ref, new = episodes(ref_path), episodes(new_path)
    n_ref, n_new = sum(map(len, ref)), sum(map(len, new))
    for i, (a, b) in enumerate(zip(ref, new)):
        for j, (x, y) in enumerate(zip(a, b)):
            if x != y:
                fx, fy = x.split(), y.split()
                what = ("reset" if j == 0 else
                        "动作" if fx[1] != fy[1] else "状态")
                return False, (f"第 {i} 个回合{'开始时' if j == 0 else f'第 {j} 步'}{what}不同：\n"
                               f"    参考 {x}\n    新的 {y}")
        if len(a) != len(b):
            return False, f"第 {i} 个回合长度不同：参考 {len(a) - 1} 步，新的 {len(b) - 1} 步"
    if len(ref) != len(new):
        return False, f"回合数不同：参考 {len(ref)}，新的 {len(new)}（前 {min(len(ref), len(new))} 个相同）"
    return True, f"{len(ref)} 个回合、{n_ref - len(ref)} 步全部相同"


def main():
    paths = sys.argv[1:]
    if not paths or len(paths) % 2:
        raise SystemExit(__doc__)
    ok_all = True
    for ref, new in zip(paths[::2], paths[1::2]):
        ok, msg = compare(ref, new)
        ok_all &= ok
        print(f"{'相同' if ok else '不同'}  {new}\n  {msg}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
