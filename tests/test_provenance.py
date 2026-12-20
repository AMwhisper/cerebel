"""训练产物的来源信息（cerebel.provenance）与 load_policy 对新旧 checkpoint 的兼容。

    python tests/test_provenance.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_provenance.py

在临时 git 仓库里核对：干净时没有 diff；改动已跟踪的文件（未暂存、已暂存）时 git_dirty 为真，diff 原文写进运行目录，
它的 SHA-256 与记录一致，而且能在仓库里反向应用（git apply -R --check，说明存下的就是工作区与 HEAD 的真实差别）；
未跟踪的文件只记路径；不是 git 仓库时不报错；environment.yml 的哈希与直接计算的一致；命令行原样记录。
load_policy：带 / 不带 provenance 的 checkpoint 都照常加载，权重相同。
"""
import hashlib
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from cerebel.config import Config
from cerebel.policies.loading import build_policy, load_policy, policy_action_spec
from cerebel.provenance import DIFF_NAME, collect, log_lines

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]


def git(repo, *args):
    return subprocess.run([*GIT, *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def make_repo(root):
    """临时仓库：一个源文件 + environment.yml，提交一次。"""
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q")
    (root / "a.py").write_text("x = 1\n")
    (root / "environment.yml").write_text("name: t\ndependencies: []\n")
    git(root, "add", "a.py", "environment.yml")
    git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))    # 不让 git 往上找到别的仓库
    return tmp_path


def test_clean_repo(isolated):
    repo = make_repo(isolated / "repo")
    out = isolated / "run"
    out.mkdir()
    info = collect(out, repo=repo, argv=["scripts/train.py", "--out", "run", "--seed", "1"])
    assert info["git_commit"] == git(repo, "rev-parse", "HEAD")
    assert info["git_dirty"] is False
    assert info["git_diff_sha256"] is None and info["git_diff_file"] is None
    assert not (out / DIFF_NAME).exists()
    assert info["git_untracked"] == []
    assert info["environment_yml_sha256"] == hashlib.sha256((repo / "environment.yml").read_bytes()).hexdigest()
    assert info["command"] == [sys.executable, "scripts/train.py", "--out", "run", "--seed", "1"]


def test_dirty_repo(isolated):
    repo = make_repo(isolated / "repo")
    (repo / "a.py").write_text("x = 2\n")                           # 未暂存的改动
    (repo / "new.py").write_text("y = 1\n")                         # 未跟踪的文件
    out = isolated / "run"
    out.mkdir()
    info = collect(out, repo=repo, argv=[])
    assert info["git_dirty"] is True
    assert info["git_diff_file"] == DIFF_NAME
    patch = (out / DIFF_NAME).read_bytes()
    assert hashlib.sha256(patch).hexdigest() == info["git_diff_sha256"]
    assert b"-x = 1" in patch and b"+x = 2" in patch and b"new.py" not in patch
    git(repo, "apply", "-R", "--check", str(out / DIFF_NAME))      # 存下的就是工作区相对 HEAD 的差别
    assert info["git_untracked"] == ["new.py"]
    assert info["git_commit"] == git(repo, "rev-parse", "HEAD")

    git(repo, "add", "a.py")                                        # 已暂存的改动也算
    info2 = collect(None, repo=repo, argv=[])
    assert info2["git_dirty"] is True and info2["git_diff_sha256"] == info["git_diff_sha256"]
    assert info2["git_diff_file"] is None                           # 没给运行目录：只记哈希

    lines = "\n".join(log_lines(info))
    assert info["git_commit"] in lines and info["git_diff_sha256"] in lines
    assert "Error" not in lines and "Traceback" not in lines        # train_smoke.sh 按这两个词判断出错


def test_not_a_repo(isolated):
    plain = isolated / "plain"
    plain.mkdir()
    info = collect(isolated / "plain", repo=plain, argv=["x"])
    assert info["git_commit"] is None and info["git_dirty"] is None and info["git_untracked"] is None
    assert info["environment_yml_sha256"] is None                   # 没有 environment.yml
    assert info["command"] == [sys.executable, "x"]
    assert "未知" in log_lines(info)[0]


def test_repo_without_commits(isolated):
    repo = isolated / "empty"
    repo.mkdir()
    git(repo, "init", "-q")
    info = collect(None, repo=repo, argv=[])
    assert info["git_commit"] is None and info["git_dirty"] is None


def tiny_ckpt(provenance):
    """很小的策略（结构参数按训练脚本的字段），存成 checkpoint 的字典。"""
    args = dict(n_obs_steps=2, horizon=16, n_action_steps=8, d=32, n_enc=1, n_dec=1, p_drop=0.0, infer_steps=2,
                object_names=False)
    a = types.SimpleNamespace(**args)
    cfg = Config(n_obs_steps=2, horizon=16, n_action_steps=8, action_dim=policy_action_spec(a).dim)
    torch.manual_seed(0)
    policy = build_policy(a, cfg)
    ck = {"policy": policy.state_dict(), "ema": policy.state_dict(), "args": args, "epoch": 0}
    if provenance is not None:
        ck["provenance"] = provenance
    return ck, policy


@pytest.mark.parametrize("with_provenance", [False, True])
def test_load_policy_old_and_new(tmp_path, with_provenance):
    prov = collect(None, argv=["train"]) if with_provenance else None
    ck, policy = tiny_ckpt(prov)
    path = tmp_path / "ck.pt"
    torch.save(ck, path)
    loaded, a, cfg, ck2 = load_policy(path, "cpu")
    assert ("provenance" in ck2) == with_provenance
    if with_provenance:
        assert ck2["provenance"] == prov
    for k, v in policy.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k


def test_load_real_old_checkpoint():
    """仓库里已有的旧 checkpoint（没有 provenance）照常加载；没有这个文件时跳过。"""
    path = Path(__file__).resolve().parents[1] / "runs/libero/names/ep0100.pt"
    if not path.is_file():
        pytest.skip("没有 runs/libero/names/ep0100.pt")
    _, _, _, ck = load_policy(path, "cpu")
    assert "provenance" not in ck


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
