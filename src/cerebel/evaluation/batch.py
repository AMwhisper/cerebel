"""二代各实验入口共用的跑批：核提交、分进程、续跑、写完才改名；载入登记的那个模型。只给 2026-12-26 之后的新入口用（gen2_memory.py、gen2_redirect.py）。

一批 = 一个目录：plan.json（提交号、清单、校验值）、<组>/<回合>.npz（有这个文件就是跑完了）、worker<i>.log、queue.jsonl。
同一条命令可以续跑：提交、清单都没变才行；已有的文件不覆盖。导入本模块不载入 torch、LIBERO。
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH
from cerebel.evaluation import handoff_design as hd


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()


def head():
    return git("rev-parse", "HEAD")


def need_clean():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("有未提交的改动：先提交再跑，记录里的运行版本才说得清")


def same_code(commit):
    """从 commit 到现在，src 和 scripts 有没有变过（中间可以只提交文档）。"""
    return subprocess.run(["git", "diff", "--quiet", commit, "HEAD", "--", "src", "scripts"]).returncode == 0


def load_json(p):
    return json.loads(Path(p).read_text())


def write_new(files):
    """{路径: 文字}：有一个已经存在就都不写。"""
    for p in files:
        if Path(p).exists():
            raise SystemExit(f"{p} 已存在，不覆盖")
    for p, text in files.items():
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(text)


def missing(out, jobs):
    return [t["file"] for t in jobs if not (Path(out) / t["file"]).exists()]


def launch(entry, out, name, plan, n_jobs, extra=()):
    """按 plan 开 n_jobs 个进程，每个跑 `entry worker <name> i n`；→ 是不是全部跑完、没有出错。plan 里要有 tasks。"""
    need_clean()
    out, plan = Path(out), dict(plan, batch=name, commit=head(), ckpt=hd.CKPT, ckpt_sha256=hd.CKPT_SHA256, ema=hd.CKPT_EMA)
    p, jobs = out / "plan.json", plan["tasks"]
    if p.exists():
        if load_json(p) != plan:
            raise SystemExit(f"{p} 与这次的提交或清单不同：不能接着跑，也不覆盖")
    else:
        write_new({p: json.dumps(plan, ensure_ascii=False, indent=1)})
    todo = len(missing(out, jobs))
    print(f"{name}：{len(jobs)} 个回合，还差 {todo} 个；提交 {plan['commit'][:7]}", flush=True)
    t0, n_jobs, procs = time.time(), min(n_jobs, max(todo, 1)), []
    for i in range(n_jobs if todo else 0):
        with open(out / f"worker{i}.log", "a") as log:
            procs.append(subprocess.Popen([sys.executable, "-u", str(entry), "worker", name, str(i), str(n_jobs), *extra],
                                          env=dict(os.environ, PYTHONNOUSERSITE="1"), stdout=log, stderr=subprocess.STDOUT))
    codes = [q.wait() for q in procs]
    left = len(missing(out, jobs))
    with open(out / "queue.jsonl", "a") as f:
        f.write(json.dumps({"wall": round(time.time() - t0, 1), "jobs": n_jobs, "ran": todo - left, "left": left, "codes": codes, "commit": plan["commit"]}) + "\n")
    print(f"总计 {time.time() - t0:.0f} 秒，退出码 {codes}，还差 {left} 个")
    return not left and not any(codes)


def save_once(path, arrays, i):
    """写完才改名；已有就报错，不覆盖。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"part{i}_{path.name}")
    np.savez_compressed(part, **arrays)
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    os.replace(part, path)


def rig():
    """载入登记的默认中间层 P1，核文件和权重的校验值 → (kit, 指令表, 记录里的来源信息)。"""
    import torch

    from cerebel.envs.libero import instruction_specs
    from cerebel.evaluation.handoff import Kit
    from cerebel.policies.loading import load_policy, policy_action_spec, weights_digest
    from cerebel.provenance import collect, sha256_file
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sha = sha256_file(hd.CKPT)
    policy, a, cfg, ck = load_policy(hd.CKPT, dev)
    ema = weights_digest(policy.state_dict())
    if (sha, ema) != (hd.CKPT_SHA256, hd.CKPT_EMA):
        raise SystemExit(f"模型不是登记的那一个：{sha} {ema}")
    if bool(getattr(a, "object_names", False)) != (ck.get("name_embeddings") is not None):
        raise SystemExit("checkpoint 的物体名字向量不对")
    specs = instruction_specs()
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    kit = Kit(policy, cfg, vec.__getitem__, ck.get("name_embeddings"), {s["text"]: s["goal"] for s in specs}, load_json(REGIONS_PATH)["instructions"], policy_action_spec(a), dev)
    prov = collect()
    return kit, specs, {"git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"], "ckpt": hd.CKPT, "ckpt_sha256": sha, "ema": ema, "control": "delta"}


def seeds_in_runs(root="runs", skip=()):
    """runs/ 里所有 JSON 文本里出现过的 "seed": 数 → {种子: 一个来源文件}。专项核对新种子与已有评估种子的重叠用。"""
    pat, out = re.compile(r'"seeds?":\s*(\[[^\]]*\]|\d+)'), {}
    for p in Path(root).rglob("*.json"):
        if any(str(p).startswith(str(s)) for s in skip):
            continue
        for m in pat.finditer(p.read_text(errors="ignore")):
            for v in re.findall(r"\d+", m.group(1)):
                out.setdefault(int(v), str(p))
    return out


if __name__ == "__main__":
    print(f"提交 {head()[:7]}，src 和 scripts 与它相同：{same_code(head())}")
