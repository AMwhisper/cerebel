"""测试半边的封存（二代 V2.1）：起点 = 回合编号 % 50，0～24 是开发半边，25～49 是测试半边。

读逐步记录只走 load_record：文件名里的回合号属于测试半边、又没有 Opened 凭证时，不打开文件就报错。
Opened 只能由 open_test_half 发：判据文件必须明确给出，并且同时满足下面几条，有一条不满足就拒绝：
  1. 它的 SHA-256 等于冻结时的值（写在运行脚本里），也等于当前提交里同一个文件的 SHA-256；
  2. 已跟踪的文件没有未提交的改动；
  3. 输出目录还不存在（通过之后立刻建好，写下 opened.json，所以打开过一次就不能再打开）。
只用标准库和 numpy。
"""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

STARTS, DEV = 50, 25
_KEY = object()


class Sealed(RuntimeError):
    """测试半边封存着，或者打开的条件不满足。"""


class Opened:
    """打开测试半边的凭证，只由 open_test_half 发。"""

    def __init__(self, key, info):
        if key is not _KEY:
            raise Sealed("Opened 只能由 open_test_half 发")
        self.info = info


def is_dev(ep):
    return ep % STARTS < DEV


def load_record(path, opened=None):
    """读一个逐步记录（…/{指令:02d}_ep{回合:03d}.npz）→ 字典。测试半边没有凭证就拒绝，而且不打开文件。"""
    m = re.fullmatch(r"\d+_ep(\d+)\.npz", Path(path).name)
    if not m:
        raise ValueError(f"认不出回合号：{path}")
    ep = int(m[1])
    if not is_dev(ep) and not isinstance(opened, Opened):
        raise Sealed(f"回合 {ep}（起点 {ep % STARTS}）属于测试半边，没有打开")
    with np.load(path) as z:
        if json.loads(str(z["meta"]))["episode"] != ep:
            raise ValueError(f"文件名与记录里的回合号不同：{path}")
        return {k: z[k] for k in z.files}


def _git(root, *a):
    p = subprocess.run(["git", *a], cwd=root, capture_output=True)
    if p.returncode:
        raise Sealed(f"git {a[0]} 失败：{p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def open_test_half(criteria, frozen_sha256, out, root):
    """核对打开的条件（见模块开头），通过就建好输出目录、写下 opened.json，返回凭证。"""
    root, out = Path(root).resolve(), Path(out)
    if criteria is None or not Path(criteria).is_file():
        raise Sealed(f"要明确给出判据文件；没有这个文件：{criteria}")
    path = Path(criteria).resolve()
    if not path.is_relative_to(root):
        raise Sealed("判据文件不在仓库里")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != frozen_sha256:
        raise Sealed(f"判据文件的 SHA-256 是 {sha}，不是冻结时的 {frozen_sha256}")
    rel = path.relative_to(root).as_posix()
    if hashlib.sha256(_git(root, "show", f"HEAD:{rel}")).hexdigest() != sha:
        raise Sealed("判据文件与当前提交里的版本不同")
    if _git(root, "status", "--porcelain", "--untracked-files=no").strip():
        raise Sealed("已跟踪的文件有未提交的改动")
    if out.exists():
        raise Sealed(f"{out} 已存在：测试半边只打开一次，不覆盖")
    info = {"criteria": rel, "sha256": sha, "commit": _git(root, "rev-parse", "HEAD").decode().strip(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.mkdir(parents=True)
    (out / "opened.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return Opened(_KEY, info)


if __name__ == "__main__":
    assert is_dev(24) and not is_dev(25) and is_dev(150) and not is_dev(199)
    try:
        load_record("runs/没有这个目录/04_ep025.npz")
    except Sealed as e:
        print("封存自检通过：", e)
    else:
        raise AssertionError("测试半边没有拦住")
