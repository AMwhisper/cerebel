"""训练产物的来源信息：训练开始时记下代码版本、环境锁文件和命令行，写进训练日志和每个 checkpoint。

    python -m cerebel.provenance        # 自检：打印当前仓库的来源信息（不写文件）

只依赖标准库（不载入 torch、numpy），不消耗任何随机数，不改变训练的数值。
字段（collect 的返回值，checkpoint 里存在 "provenance" 键下）：
  git_commit              代码所在 git 仓库的 HEAD 提交号；不是 git 仓库、没有提交或找不到 git 时为 None
  git_dirty               已跟踪的文件相对 HEAD 有没有改动（已暂存 + 未暂存，即 git diff HEAD 非空）；查不到时为 None
  git_diff_sha256         git diff HEAD --binary 原文（字节）的 SHA-256；没有改动时为 None
  git_diff_file           diff 原文另存的文件名（在运行目录里，DIFF_NAME）；没有改动或没给运行目录时为 None
  git_untracked           未跟踪、也没被 .gitignore 忽略的文件（只记路径，不在 diff 里）
  environment_yml_sha256  仓库里 environment.yml 的 SHA-256（锁文件，不是对实际环境的核对）；没有这个文件时为 None
  command                 完整命令行：[解释器, *sys.argv]（shell 的重定向看不到）
  cwd                     运行时的当前目录（命令行里的相对路径相对它）
  started_at              开始时间（本地时间，ISO 8601）
  data                    数据版本（data_provenance 的返回值，训练脚本在读完数据之后补上）：
    files                   训练实际读取的每个数据文件：{"role", "path"（绝对路径）, "bytes", "sha256"（完整内容）}
    split_manifest_sha256   训练 / 验证划分清单原文（UTF-8 字节）的 SHA-256
    split_manifest_file     清单原文另存的文件名（在运行目录里，MANIFEST_NAME）；没给运行目录时为 None
    generation_config       预留：示教生成的配置（生成数据进入训练时再填），现在为 None
    source_demo_ids         预留：生成示教的来源示教，现在为 None
    hash_seconds            算这些哈希用的时间（秒）
旧 checkpoint 没有这些字段，load_policy 不读它们，照常加载。
"""
import hashlib
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]                      # 代码所在的目录（src/cerebel/ 的上两级，即仓库根目录）
DIFF_NAME = "git_diff.patch"                                        # 未提交改动的原文，存在运行目录里
MANIFEST_NAME = "split_manifest.tsv"                                # 训练 / 验证划分清单的原文，存在运行目录里


def _git(args, cwd):
    """运行 git 命令，返回 stdout 字节；失败（不是仓库、没有提交、找不到 git）返回 None。"""
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    return r.stdout


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_stream(path, chunk=1 << 20):
    """按块读完整个文件算 SHA-256（大文件不必一次读进内存）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path):
    """文件的 SHA-256；文件不存在时返回 None。"""
    p = Path(path)
    return _sha256_stream(p) if p.is_file() else None


def file_record(role, path):
    """一个实际读取的数据文件：角色、绝对路径、字节数、完整内容的 SHA-256。文件不存在就报错（它刚被读过）。"""
    p = Path(path).resolve()
    return {"role": role, "path": str(p), "bytes": p.stat().st_size, "sha256": _sha256_stream(p)}


def data_provenance(files, manifest_text, out_dir=None):
    """数据版本（字段见模块说明的 data）。

    files：[(角色, 路径), ...]，训练实际读取的每个数据文件（原始数据、每份增强数据、指令 / 名字向量文件），按给定顺序。
    manifest_text：训练 / 验证划分清单的原文（如 cerebel.data.libero_goal.split_manifest 的输出）；
      给了 out_dir 时原文写到 out_dir/MANIFEST_NAME，哈希就是这个文件的字节的 SHA-256。
    """
    t0 = time.monotonic()
    raw = manifest_text.encode("utf-8")
    info = {"files": [file_record(role, p) for role, p in files], "split_manifest_sha256": sha256_bytes(raw),
            "split_manifest_file": None, "generation_config": None, "source_demo_ids": None}
    if out_dir is not None:
        Path(out_dir, MANIFEST_NAME).write_bytes(raw)
        info["split_manifest_file"] = MANIFEST_NAME
    info["hash_seconds"] = round(time.monotonic() - t0, 3)
    return info


def collect(out_dir=None, repo=CODE_DIR, argv=None):
    """收集来源信息（字段见模块说明）。给了 out_dir 且有未提交改动时，把 diff 原文写到 out_dir/DIFF_NAME。"""
    argv = list(sys.argv if argv is None else argv)
    info = {"git_commit": None, "git_dirty": None, "git_diff_sha256": None, "git_diff_file": None, "git_untracked": None,
            "environment_yml_sha256": None, "command": [sys.executable, *argv], "cwd": os.getcwd(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    top = _git(["rev-parse", "--show-toplevel"], repo)
    root = Path(top.decode().strip()) if top else Path(repo)       # environment.yml 在仓库根目录
    info["environment_yml_sha256"] = sha256_file(root / "environment.yml")
    if top is None:
        return info
    head = _git(["rev-parse", "--verify", "HEAD"], repo)
    if head is None:                                                # 还没有提交
        return info
    info["git_commit"] = head.decode().strip()
    diff = _git(["diff", "HEAD", "--binary", "--no-color", "--no-ext-diff"], repo)   # 已暂存 + 未暂存（只含已跟踪的文件）
    untracked = _git(["ls-files", "--others", "--exclude-standard", "-z"], repo)
    if untracked is not None:
        info["git_untracked"] = [p for p in untracked.decode().split("\0") if p]
    if diff is None:
        return info
    info["git_dirty"] = len(diff) > 0
    if diff:
        info["git_diff_sha256"] = sha256_bytes(diff)
        if out_dir is not None:
            Path(out_dir, DIFF_NAME).write_bytes(diff)
            info["git_diff_file"] = DIFF_NAME
    return info


def log_lines(info):
    """写进训练日志的几行（不含 diff 原文）。"""
    dirty = {True: "有", False: "无", None: "未知"}[info["git_dirty"]]
    lines = [f"来源：git 提交 {info['git_commit']}  未提交改动：{dirty}"]
    if info["git_dirty"]:
        where = f"，原文存在 {info['git_diff_file']}" if info["git_diff_file"] else ""
        lines.append(f"  未提交改动的 SHA-256 {info['git_diff_sha256']}{where}")
    if info["git_untracked"]:
        lines.append(f"  未跟踪的文件 {len(info['git_untracked'])} 个：" + "，".join(info["git_untracked"][:10])
                     + ("……" if len(info["git_untracked"]) > 10 else ""))
    lines.append(f"  environment.yml 的 SHA-256 {info['environment_yml_sha256']}")
    lines.append(f"  命令行：{shlex.join(info['command'])}")
    lines.append(f"  当前目录：{info['cwd']}  开始时间：{info['started_at']}")
    return lines


def data_log_lines(data):
    """数据版本写进训练日志的几行（data_provenance 的返回值）。"""
    lines = [f"数据：{r['role']} {r['path']}（{r['bytes']} 字节）SHA-256 {r['sha256']}" for r in data["files"]]
    where = f"，原文存在 {data['split_manifest_file']}" if data["split_manifest_file"] else ""
    lines.append(f"  训练 / 验证划分清单的 SHA-256 {data['split_manifest_sha256']}{where}")
    lines.append(f"  哈希耗时 {data['hash_seconds']:.2f} 秒")
    return lines


if __name__ == "__main__":                                          # 自检：打印当前仓库的来源信息
    for line in log_lines(collect()):
        print(line)
