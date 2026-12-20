"""训练产物的来源信息（cerebel.provenance）与 load_policy 对新旧 checkpoint 的兼容。

    python tests/test_provenance.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_provenance.py

在临时 git 仓库里核对：干净时没有 diff；改动已跟踪的文件（未暂存、已暂存）时 git_dirty 为真，diff 原文写进运行目录，
它的 SHA-256 与记录一致，而且能在仓库里反向应用（git apply -R --check，说明存下的就是工作区与 HEAD 的真实差别）；
未跟踪的文件只记路径；不是 git 仓库时不报错；environment.yml 的哈希与直接计算的一致；命令行原样记录。
load_policy：带 / 不带 provenance 的 checkpoint 都照常加载，权重相同。
数据版本：每个文件的哈希与直接计算的一致；划分清单原文写进运行目录、哈希就是文件字节的 SHA-256；清单与片段顺序无关，
按 (split, task_id, 示教编号, start) 排序，训练 / 验证重叠时报错；真实数据上 528 个训练片段、22 个验证片段，每条指令 2 个验证片段。
"""
import hashlib
import subprocess
import sys
import types
from pathlib import Path

import h5py
import pytest
import torch

from cerebel.config import Config
from cerebel.policies.loading import build_policy, load_policy, policy_action_spec
from cerebel.data.libero_goal import MANIFEST_HEADER, LiberoGoalTokenDataset, load_segments, split_manifest
from cerebel.provenance import DIFF_NAME, MANIFEST_NAME, collect, data_log_lines, data_provenance, log_lines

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


def test_data_provenance(tmp_path):
    a, b = tmp_path / "a.hdf5", tmp_path / "b.pt"
    a.write_bytes(b"\x00\x01" * 300000)                              # 比读块大，检查分块读的哈希
    b.write_bytes(b"emb")
    manifest = "split\ttask_id\ndemo\t\u4e2d\n"                   # 含非 ASCII：按 UTF-8 字节算
    out = tmp_path / "run"
    out.mkdir()
    d = data_provenance([("states", a), ("embeddings", b)], manifest, out)
    assert [r["role"] for r in d["files"]] == ["states", "embeddings"]
    for r, f in zip(d["files"], (a, b)):
        assert r["path"] == str(f.resolve()) and r["bytes"] == f.stat().st_size
        assert r["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert (out / MANIFEST_NAME).read_bytes() == manifest.encode("utf-8") and d["split_manifest_file"] == MANIFEST_NAME
    assert d["split_manifest_sha256"] == hashlib.sha256((out / MANIFEST_NAME).read_bytes()).hexdigest()
    assert d["generation_config"] is None and d["source_demo_ids"] is None
    lines = data_log_lines(d)
    assert len(lines) == 4 and not any("Error" in x or "Traceback" in x for x in lines)
    d2 = data_provenance([("states", a)], manifest)                  # 不给运行目录：不写文件
    assert d2["split_manifest_file"] is None and d2["split_manifest_sha256"] == d["split_manifest_sha256"]
    with pytest.raises(FileNotFoundError):
        data_provenance([("aug", tmp_path / "missing.hdf5")], manifest)


def fake_states(path):
    """只有任务组和 task_id 属性的提取文件（split_manifest 只读这些）。"""
    with h5py.File(path, "w") as f:
        f.create_group("task_b").attrs["task_id"] = 0
        f.create_group("task_a").attrs["task_id"] = 1
    return Config(states_path=str(path))


def seg(task, demo, start=0, instr=0):
    return {"task": task, "demo": demo, "start": start, "instr": instr}


def test_split_manifest_order(tmp_path):
    cfg = fake_states(tmp_path / "s.hdf5")
    instructions = ["open", "put"]
    train = [seg("task_a", "demo_10"), seg("task_a", "demo_2", 30, 1), seg("task_a", "demo_2", 0, 0), seg("task_b", "demo_1")]
    val = [seg("task_b", "demo_3")]
    m = split_manifest(cfg, train, val, instructions)
    assert split_manifest(cfg, train[::-1], val, instructions) == m              # 与片段顺序无关
    lines = m.split("\n")
    assert lines[0] == "\t".join(MANIFEST_HEADER) and lines[-1] == "" and m.endswith("\n")
    assert lines[1:-1] == ["train\t0\ttask_b\tdemo_1\t0\t0\topen",        # 按 task_id、示教编号（数值）、起点排序
                           "train\t1\ttask_a\tdemo_2\t0\t0\topen",
                           "train\t1\ttask_a\tdemo_2\t30\t1\tput",
                           "train\t1\ttask_a\tdemo_10\t0\t0\topen",
                           "val\t0\ttask_b\tdemo_3\t0\t0\topen"]
    with pytest.raises(AssertionError):                                         # 同一条示教同时在训练和验证里
        split_manifest(cfg, train, [seg("task_a", "demo_10", 50, 1)], instructions)
    with pytest.raises(AssertionError):                                         # 重复的片段
        split_manifest(cfg, train + [train[0]], val, instructions)


def test_split_manifest_real():
    """真实数据：清单的行数、划分不重叠、每条指令 2 个验证片段；数据集报告读过的文件。没有提取文件时跳过。"""
    cfg = Config()
    if not Path(cfg.states_path).is_file():
        pytest.skip("没有提取文件")
    segments, instructions, _ = load_segments(cfg)
    kw = dict(segments=segments, instructions=instructions)
    tr, va = LiberoGoalTokenDataset(cfg, train=True, **kw), LiberoGoalTokenDataset(cfg, train=False, **kw)
    rows = [x.split("\t") for x in split_manifest(cfg, tr.segments, va.segments, instructions).splitlines()[1:]]
    assert len(rows) == 550 and sum(r[0] == "train" for r in rows) == 528
    train_demos = {(r[1], r[3]) for r in rows if r[0] == "train"}
    assert not train_demos & {(r[1], r[3]) for r in rows if r[0] == "val"}
    assert sorted(int(r[5]) for r in rows if r[0] == "val") == sorted(list(range(11)) * 2)
    assert [role for role, _ in tr.data_files()] == ["states", "embeddings"]
    assert str(tr.data_files()[0][1]) == cfg.states_path


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
