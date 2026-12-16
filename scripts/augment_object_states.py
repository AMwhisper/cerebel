#!/usr/bin/env python3
"""Object-state augmentation for LIBERO-Goal demonstrations (Cerebel).

Idea
----
For each demo, pick ONE non-target object (an object the instruction does not
mention), drop it from above a random spot in the workspace with a random
orientation, let physics settle it while everything else is frozen, then replay
the ORIGINAL action sequence open-loop from the modified initial state.

A copy is kept only if all of these hold:
  1. the object settled stably on a static surface (table, rack, cabinet top,
     stove, ...), does not touch the robot or another free object, and did not
     fall off the table;
  2. during replay the robot never touched it and it never moved
     (position <= --pos_tol, angle <= --rot_tol_deg);
  3. the task still succeeds at the last step.
Since the object never interacts with the robot, the human actions remain valid
labels; the stored states are the re-simulated ones.

Output: one HDF5 per input file, same layout and time convention as the LIBERO
originals (states[t] = sim state BEFORE action t; obs[t] = observation AFTER
action t), so the existing Cerebel conversion pipeline can read it unchanged.

Usage
-----
  # 0) gate: replay unperturbed demos; must reproduce success and the eef path
  python scripts/augment_object_states.py --check_replay 5
  # 1) small trial
  python scripts/augment_object_states.py --demos 3 --copies 1 --out_dir /tmp/objaug_trial
  # 2) full run
  python scripts/augment_object_states.py --copies 2
"""

import argparse                                    # command-line parsing
import json                                        # (de)serialize attrs and the report
import multiprocessing as mp                       # one worker process per HDF5 file
import os                                          # path utilities and atomic rename
import re                                          # tokenize the instruction
import time                                        # wall-clock timing per file
from collections import Counter                    # tallies of rejection reasons etc.
from pathlib import Path                           # path handling

import h5py                                        # read/write LIBERO HDF5 files
import numpy as np                                 # numerics

ROBOT_PREFIXES = ("robot0_", "gripper0_")          # body-name prefixes of the arm and the gripper
MJ_JNT_FREE = 0                                    # MuJoCo enum value of mjJNT_FREE (free joint)
RAY_TOP_Z = 3.0                                    # height (m) the downward ray starts from


# ----------------------------------------------------------------------------
# Quaternion helpers (MuJoCo order: w, x, y, z)
# ----------------------------------------------------------------------------
def quat_mul(a, b):
    """Hamilton product a * b, both in (w, x, y, z)."""
    w1, x1, y1, z1 = a                             # unpack the left quaternion
    w2, x2, y2, z2 = b                             # unpack the right quaternion
    return np.array([                              # standard Hamilton product formula
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,     # scalar part
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,     # x component
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,     # y component
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,     # z component
    ])


def axis_angle_quat(axis, angle):
    """Unit quaternion for a rotation of `angle` rad about `axis`."""
    axis = np.asarray(axis, dtype=float)           # make sure it is a float array
    axis = axis / np.linalg.norm(axis)             # normalize the rotation axis
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])  # (w, x, y, z)


def sample_orientation(rng, q_init, tilt_max):
    """Random yaw about world z, then a random tilt (<= tilt_max) about a random horizontal axis."""
    yaw = rng.uniform(-np.pi, np.pi)               # uniform yaw angle
    phi = rng.uniform(-np.pi, np.pi)               # direction of the horizontal tilt axis
    tilt = rng.uniform(0.0, tilt_max)              # tilt magnitude
    q_yaw = axis_angle_quat([0.0, 0.0, 1.0], yaw)  # yaw rotation about world z
    q_tilt = axis_angle_quat([np.cos(phi), np.sin(phi), 0.0], tilt)  # tilt about a horizontal axis
    q = quat_mul(q_tilt, quat_mul(q_yaw, q_init))  # world-frame composition: init -> yaw -> tilt
    return q / np.linalg.norm(q)                   # renormalize against round-off


def quat_angle(q1, q2):
    """Rotation angle (rad) between two orientations, sign-invariant."""
    c = abs(float(np.dot(q1, q2))) / (np.linalg.norm(q1) * np.linalg.norm(q2))  # |cos(theta/2)|
    return 2.0 * np.arccos(np.clip(c, -1.0, 1.0))  # theta = 2 * arccos(|<q1, q2>|)


# ----------------------------------------------------------------------------
# Which objects may be perturbed
# ----------------------------------------------------------------------------
def split_targets(object_names, instruction):
    """An object is a target if any word of its name (digits dropped) appears in the instruction."""
    words = set(re.findall(r"[a-z]+", instruction.lower()))      # words of the instruction
    targets, others = [], []                                     # target / non-target lists
    for name in object_names:                                    # e.g. "akita_black_bowl_1"
        tokens = {t for t in name.lower().split("_") if not t.isdigit()}  # {"akita", "black", "bowl"}
        (targets if words & tokens else others).append(name)     # any shared word -> target
    return sorted(targets), sorted(others)                       # sorted for reproducibility


# ----------------------------------------------------------------------------
# Environment setup (mirrors LIBERO's scripts/create_dataset.py)
# ----------------------------------------------------------------------------
def _s(x):
    """Decode HDF5 attrs that may come back as bytes."""
    return x.decode() if isinstance(x, bytes) else x            # bytes -> str, str unchanged


def make_env(h5_path):
    """Build the LIBERO env described by the HDF5 header, without cameras or rendering."""
    from libero.libero import get_libero_path                   # resolves LIBERO's bddl folder
    from libero.libero.envs import TASK_MAPPING                 # problem_name -> env class
    with h5py.File(h5_path, "r") as f:                          # read only the header
        attrs = f["data"].attrs                                 # dataset-level attributes
        env_args = json.loads(_s(attrs["env_args"]))            # env constructor arguments
        problem = json.loads(_s(attrs["problem_info"]))         # problem name and instruction
        bddl_rel = Path(_s(attrs["bddl_file_name"]))            # bddl path relative to the original repo
    bddl = os.path.join(get_libero_path("bddl_files"), bddl_rel.parent.name, bddl_rel.name)  # local path
    kw = dict(env_args.get("env_kwargs", {}))                   # original kwargs, if stored
    kw.setdefault("robots", ["Panda"])                          # fallback robot
    if "controller_configs" not in kw:                          # fallback controller
        from robosuite import load_controller_config            # robosuite controller presets
        kw["controller_configs"] = load_controller_config(default_controller="OSC_POSE")  # LIBERO default
    kw.update(                                                  # overrides for headless replay
        bddl_file_name=bddl,                                    # local bddl file
        has_renderer=False,                                     # no on-screen viewer
        has_offscreen_renderer=False,                           # no off-screen rendering
        use_camera_obs=False,                                   # no images needed
        ignore_done=True,                                       # never terminate on horizon
        reward_shaping=True,                                    # same as create_dataset.py
        control_freq=20,                                        # LIBERO control rate
    )
    env = TASK_MAPPING[problem["problem_name"]](**kw)           # instantiate the env
    return env, problem["language_instruction"]                 # env and its instruction


def reset_to_demo(env, model_xml, state0, retries=10):
    """Load the demo's own scene XML (fixture placement differs per demo) and its first state."""
    import libero.libero.utils.utils as libero_utils            # fixes absolute asset paths in the XML
    for _ in range(retries):                                    # LIBERO's reset can fail on placement sampling
        try:
            env.reset()                                         # normal reset first, as create_dataset.py does
            break                                               # success
        except Exception:                                       # placement failure: retry
            continue
    xml = libero_utils.postprocess_model_xml(_s(model_xml), {}) # rewrite asset paths for this machine
    env.reset_from_xml_string(xml)                              # rebuild the sim from the demo's XML
    env.sim.reset()                                             # clear sim data
    load_state(env, state0)                                     # set the recorded first state


def load_state(env, state):
    """Set a flattened [time, qpos, qvel] state and refresh controller / observables."""
    env.sim.set_state_from_flattened(state)                     # write the full sim state
    env.sim.forward()                                           # recompute derived quantities
    for robot in getattr(env, "robots", []):                    # reset the OSC goal to the current pose
        ctrl = getattr(robot, "controller", None)               # controller of this arm
        if ctrl is not None and hasattr(ctrl, "reset_goal"):    # only if the API exists
            try:
                ctrl.reset_goal()                               # goal = current eef pose
            except Exception:                                   # older/newer API: ignore
                pass
    if hasattr(env, "_update_observables"):                     # robosuite >= 1.2
        env._update_observables(force=True)                     # refresh cached observations


# ----------------------------------------------------------------------------
# Scene bookkeeping on the raw MuJoCo model
# ----------------------------------------------------------------------------
class SceneIndex:
    """Free-joint addresses, geom sets and workspace bounds for one loaded scene."""

    def __init__(self, env):
        import mujoco                                           # raw MuJoCo bindings
        self.m = m = env.sim.model._model                       # raw mjModel behind robosuite's wrapper
        self.d = d = env.sim.data._data                         # raw mjData behind robosuite's wrapper
        bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""  # body id -> name
        self.root_name = [bname(m.body_rootid[b]) for b in range(m.nbody)]  # name of each body's root body
        gbody = m.geom_bodyid                                   # body id of every geom
        self.robot_geoms = {g for g in range(m.ngeom) if bname(gbody[g]).startswith(ROBOT_PREFIXES)}  # arm + gripper
        obj_names = list(getattr(env, "objects_dict", {}).keys())     # LIBERO free objects, e.g. "plate_1"
        fix_names = list(getattr(env, "fixtures_dict", {}).keys())    # LIBERO fixtures, e.g. "wine_rack_1"
        self.obj = {}                                           # name -> addresses, geoms, radius
        for j in range(m.njnt):                                 # scan all joints
            if int(m.jnt_type[j]) != MJ_JNT_FREE:               # only free joints belong to movable objects
                continue
            root = int(m.body_rootid[m.jnt_bodyid[j]])          # top-level body of this object
            rname = bname(root)                                 # e.g. "wine_bottle_1_main"
            match = [n for n in obj_names if rname.startswith(n)]  # map body name to object name
            if not match and obj_names:                         # a free body that is not a listed object
                continue
            name = max(match, key=len) if match else rname      # longest match, or the body name as fallback
            geoms = {g for g in range(m.ngeom) if int(m.body_rootid[gbody[g]]) == root}  # all geoms of the object
            radius = max(np.linalg.norm(d.geom_xpos[g] - d.xpos[root]) + m.geom_rbound[g] for g in geoms)  # bounding radius
            self.obj[name] = dict(qadr=int(m.jnt_qposadr[j]),  # start of its 7 qpos (pos + quat)
                                  vadr=int(m.jnt_dofadr[j]),   # start of its 6 qvel (lin + ang)
                                  root=root, geoms=geoms, radius=float(radius))
        self.free_geoms = set().union(*(o["geoms"] for o in self.obj.values()))  # geoms of all free objects
        self.fixture_xy = []                                    # xy centers of fixtures (for biased sampling)
        for fname in fix_names:                                 # find each fixture's top-level body
            for b in range(1, m.nbody):                         # skip the world body
                if int(m.body_parentid[b]) == 0 and bname(b).startswith(fname):  # child of world, matching name
                    self.fixture_xy.append(d.xpos[b][:2].copy())  # its xy position
                    break
        pts = np.array([d.xpos[o["root"]][:2] for o in self.obj.values()] + self.fixture_xy)  # all scene xy points
        self.xy_lo, self.xy_hi = pts.min(axis=0), pts.max(axis=0)  # workspace bounding box
        self.floor_guard = min(d.xpos[o["root"]][2] for o in self.obj.values()) - 0.05  # below this = fell off


def contact_partners(d, geoms):
    """Geoms currently in contact with any geom in `geoms` (excluding self-contacts)."""
    out = []                                                    # partner geom ids
    for i in range(d.ncon):                                     # active contacts only
        c = d.contact[i]                                        # one contact record
        if hasattr(c, "geom1"):                                 # MuJoCo 2.x field names
            g1, g2 = int(c.geom1), int(c.geom2)
        else:                                                   # newer MuJoCo: geom[2]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
        if g1 in geoms and g2 not in geoms:                     # object geom vs something else
            out.append(g2)
        elif g2 in geoms and g1 not in geoms:                   # same, other order
            out.append(g1)
    return out


# ----------------------------------------------------------------------------
# Perturbation: sample a drop pose, settle it, build the new initial state
# ----------------------------------------------------------------------------
def sample_drop(rng, idx, name, q_init, args):
    """Random xy (uniform, or near a random fixture), surface height by a downward ray, random orientation."""
    import mujoco                                               # raw bindings for mj_ray
    m, d, o = idx.m, idx.d, idx.obj[name]                       # model, data, object record
    if idx.fixture_xy and rng.random() < args.fixture_bias:     # with prob. fixture_bias: near a fixture
        c = idx.fixture_xy[rng.integers(len(idx.fixture_xy))]   # every fixture treated equally
        xy = c + rng.normal(0.0, args.fixture_sigma, size=2)    # Gaussian around its center
    else:                                                       # otherwise uniform over the workspace
        xy = rng.uniform(idx.xy_lo - args.margin, idx.xy_hi + args.margin)
    d.qpos[o["qadr"]:o["qadr"] + 3] = [0.0, 0.0, -10.0]         # park the object far below so the ray ignores it
    mujoco.mj_forward(m, d)                                     # update geom positions
    pnt = np.array([xy[0], xy[1], RAY_TOP_Z], dtype=np.float64) # ray origin high above the scene
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)          # pointing straight down
    geomid = np.zeros(1, dtype=np.int32)                        # output: id of the geom hit
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)        # collision geoms (group 0) only
    dist = mujoco.mj_ray(m, d, pnt, vec, group, 1, -1, geomid)  # include static geoms, exclude no body
    if dist < 0:                                                # nothing in group 0: retry with all groups
        dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, -1, geomid)
    if dist < 0:                                                # still nothing below this xy
        return None, "ray_miss"
    if int(geomid[0]) in idx.robot_geoms:                       # the arm is right above/below this spot
        return None, "ray_robot"
    z = RAY_TOP_Z - dist + o["radius"] + 0.01                   # start just above the surface, no interpenetration
    quat = sample_orientation(rng, q_init, np.deg2rad(args.tilt_max_deg))  # random orientation
    return np.concatenate([[xy[0], xy[1], z], quat]), None      # 7-D free-joint pose


def settle(idx, name, pose, args):
    """Drop the object at `pose` and step physics with everything else frozen until it rests."""
    import mujoco                                               # raw stepping
    m, d, o = idx.m, idx.d, idx.obj[name]                       # model, data, object record
    qa, va = o["qadr"], o["vadr"]                               # its qpos / qvel addresses
    d.qpos[qa:qa + 7] = pose                                    # place it
    d.qvel[va:va + 6] = 0.0                                     # at rest
    mujoco.mj_forward(m, d)                                     # consistent derived quantities
    q_ref = d.qpos.copy()                                       # reference for the frozen DOFs
    keep_q = np.ones(m.nq, dtype=bool)                          # qpos entries to freeze ...
    keep_q[qa:qa + 7] = False                                   # ... except this object's
    keep_v = np.ones(m.nv, dtype=bool)                          # qvel entries to zero ...
    keep_v[va:va + 6] = False                                   # ... except this object's
    calm = 0                                                    # consecutive quiet steps
    for step in range(args.settle_max):                         # bounded settling
        mujoco.mj_step(m, d)                                    # one physics step
        d.qpos[keep_q] = q_ref[keep_q]                          # robot, other objects, drawers stay put
        d.qvel[keep_v] = 0.0                                    # and motionless
        v = d.qvel[va:va + 6]                                   # object velocity (lin, ang)
        if not np.all(np.isfinite(v)) or np.abs(v).max() > 50.0:  # exploded
            return None, "unstable", None
        quiet = np.linalg.norm(v[:3]) < 5e-3 and np.linalg.norm(v[3:]) < 5e-2  # m/s and rad/s thresholds
        calm = calm + 1 if quiet else 0                         # count consecutive quiet steps
        if step >= 100 and calm >= 50:                          # rested long enough
            break
    else:                                                       # loop ran out
        return None, "not_settled", None
    mujoco.mj_forward(m, d)                                     # fresh contacts for the checks below
    settled = d.qpos[qa:qa + 7].copy()                          # final resting pose
    if settled[2] < idx.floor_guard:                            # fell off the table
        return None, "fell_off", None
    partners = contact_partners(d, o["geoms"])                  # what it rests on / touches
    if not partners:                                            # resting must involve contact
        return None, "no_support", None
    if any(g in idx.robot_geoms for g in partners):             # touching the arm
        return None, "touch_robot", None
    if any(g in idx.free_geoms for g in partners):              # touching another free object (kept simple)
        return None, "touch_object", None
    support = sorted({idx.root_name[m.geom_bodyid[g]] for g in partners})  # names of supporting bodies
    return settled, None, support


def make_init_state(env, idx, name, state0, settled):
    """Original first state with only this object's pose replaced (zero velocity)."""
    load_state(env, state0)                                     # back to the recorded first state
    o, d = idx.obj[name], idx.d                                 # object record, raw data
    d.qpos[o["qadr"]:o["qadr"] + 7] = settled                   # insert the settled pose
    d.qvel[o["vadr"]:o["vadr"] + 6] = 0.0                       # at rest
    env.sim.forward()                                           # update derived quantities
    return env.sim.get_state().flatten()                        # [time, qpos, qvel]


# ----------------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------------
def replay(env, idx, state0, actions, name=None, ref_pose=None, args=None, ref_eef=None):
    """Open-loop replay; records LIBERO-style arrays. With `name`, enforces no contact / no motion."""
    from robosuite.utils import transform_utils as T            # quat2axisangle (xyzw input)
    load_state(env, state0)                                     # start state
    keys = ("states", "rewards", "ee_pos", "ee_ori", "gripper_states", "joint_states", "robot_states")
    rec = {k: [] for k in keys}                                 # per-step records
    max_dev = 0.0                                               # max eef deviation from the reference path
    rot_tol = np.deg2rad(args.rot_tol_deg) if args else None    # rotation tolerance in rad
    for t, a in enumerate(actions):                             # step through the human actions
        rec["states"].append(env.sim.get_state().flatten())     # state BEFORE action t (LIBERO convention)
        obs, reward, _, _ = env.step(a)                         # apply action t
        eef, quat = obs["robot0_eef_pos"], obs["robot0_eef_quat"]  # observation AFTER action t
        rec["rewards"].append(float(reward))                    # reward after action t
        rec["ee_pos"].append(eef)                               # eef position
        rec["ee_ori"].append(T.quat2axisangle(quat))            # eef orientation as axis-angle (3-D)
        rec["gripper_states"].append(obs["robot0_gripper_qpos"])  # two finger joints
        rec["joint_states"].append(obs["robot0_joint_pos"])     # seven arm joints
        rec["robot_states"].append(np.concatenate([obs["robot0_gripper_qpos"], eef, quat]))  # 9-D, as in LIBERO
        if ref_eef is not None:                                 # check mode: compare with recorded eef path
            max_dev = max(max_dev, float(np.linalg.norm(eef - ref_eef[t])))
        if name is not None:                                    # augmentation mode: guard the perturbed object
            o = idx.obj[name]                                   # its record
            if any(g in idx.robot_geoms for g in contact_partners(idx.d, o["geoms"])):  # robot touched it
                return None, "robot_contact", max_dev
            pose = idx.d.qpos[o["qadr"]:o["qadr"] + 7]          # its current pose
            moved = np.linalg.norm(pose[:3] - ref_pose[:3]) > args.pos_tol  # translated too far
            turned = quat_angle(pose[3:], ref_pose[3:]) > rot_tol           # rotated too far
            if moved or turned:                                 # disturbed (directly or indirectly)
                return None, "object_moved", max_dev
    if not bool(env._check_success()):                          # task predicate at the last step
        return None, "task_failed", max_dev
    return rec, None, max_dev                                   # accepted


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def write_demo(parent, name, src, actions, rec, extra_attrs):
    """Write one demo group in the LIBERO layout."""
    g = parent.create_group(name)                               # new demo group
    n = len(actions)                                            # number of steps
    g.create_dataset("actions", data=np.asarray(actions))       # original human actions
    g.create_dataset("states", data=np.asarray(rec["states"]))  # re-simulated states (before each action)
    g.create_dataset("robot_states", data=np.asarray(rec["robot_states"]))  # 9-D robot state
    g.create_dataset("rewards", data=np.asarray(rec["rewards"]))            # per-step reward
    dones = np.zeros(n, dtype=np.uint8)                         # done flags
    dones[-1] = 1                                               # last step marks the end, as in LIBERO
    g.create_dataset("dones", data=dones)                       # write them
    ob = g.create_group("obs")                                  # observation subgroup (no images)
    ee_pos, ee_ori = np.asarray(rec["ee_pos"]), np.asarray(rec["ee_ori"])  # eef pose arrays
    ob.create_dataset("ee_pos", data=ee_pos)                    # eef position
    ob.create_dataset("ee_ori", data=ee_ori)                    # eef axis-angle
    ob.create_dataset("ee_states", data=np.hstack([ee_pos, ee_ori]))         # 6-D eef state
    ob.create_dataset("gripper_states", data=np.asarray(rec["gripper_states"]))  # finger joints
    ob.create_dataset("joint_states", data=np.asarray(rec["joint_states"]))      # arm joints
    g.attrs["model_file"] = src.attrs["model_file"]             # same scene XML as the source demo
    g.attrs["init_state"] = np.asarray(rec["states"][0])        # new first state
    g.attrs["num_samples"] = n                                  # length
    for k, v in extra_attrs.items():                            # provenance of the augmentation
        g.attrs[k] = v


def demo_names(group):
    """demo_0, demo_1, ... in numeric order."""
    return sorted(group.keys(), key=lambda s: int(s.split("_")[-1]))  # numeric, not lexicographic


# ----------------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------------
def process_file(task):
    """Augment one HDF5 file; returns statistics."""
    path, file_idx, args = task                                 # unpack the work item
    t0 = time.time()                                            # timing
    env, instr = make_env(path)                                 # env for this task
    st = dict(file=Path(path).name, instruction=instr, accepted=0, attempts=0,
              reasons=Counter(), support=Counter(), objects=Counter())  # statistics
    out_path = Path(args.out_dir) / Path(path).name             # final output file
    tmp_path = out_path.with_suffix(".tmp")                     # write here, rename at the end
    with h5py.File(path, "r") as fin, h5py.File(tmp_path, "w") as fout:
        din, dout = fin["data"], fout.create_group("data")      # input / output data groups
        for k, v in din.attrs.items():                          # copy dataset-level attrs
            dout.attrs[k] = v
        names = demo_names(din)                                 # source demos
        next_id, total = 0, 0                                   # output demo counter, total steps
        if args.include_original:                               # keep the originals in the same file
            for n in names:
                fin.copy(din[n], dout, name=n)                  # verbatim copy (including images)
                total += len(din[n]["actions"])                 # count their steps
            next_id = len(names)                                # augmented demos are numbered after them
        targets = others = None                                 # filled after the first scene load
        for di, n in enumerate(names[: args.demos or None]):    # optionally only the first few demos
            src = din[n]                                        # source demo group
            states, actions = src["states"][()], src["actions"][()]  # recorded states and actions
            reset_to_demo(env, src.attrs["model_file"], states[0])   # this demo's scene and first state
            idx = SceneIndex(env)                               # addresses and geoms for this scene
            if targets is None:                                 # decide once per file
                targets, others = split_targets(list(idx.obj), instr)
                st["targets"], st["non_targets"] = targets, others
            if not others:                                      # nothing that may be moved
                break
            for k in range(args.copies):                        # augmented copies per demo
                rng = np.random.default_rng([args.seed, file_idx, di, k])  # reproducible per copy
                for _ in range(args.max_attempts):              # resample until accepted
                    st["attempts"] += 1                         # count attempts
                    name = others[rng.integers(len(others))]    # one non-target object
                    load_state(env, states[0])                  # clean first state
                    o = idx.obj[name]                           # its record
                    q_init = idx.d.qpos[o["qadr"] + 3:o["qadr"] + 7].copy()  # its original orientation
                    pose, why = sample_drop(rng, idx, name, q_init, args)    # candidate drop pose
                    if pose is None:
                        st["reasons"][why] += 1
                        continue
                    load_state(env, states[0])                  # undo the parking done by sample_drop
                    settled, why, support = settle(idx, name, pose, args)    # physics decides where it rests
                    if settled is None:
                        st["reasons"][why] += 1
                        continue
                    init = make_init_state(env, idx, name, states[0], settled)  # new first state
                    rec, why, _ = replay(env, idx, init, actions, name, settled, args)  # open-loop replay
                    if rec is None:
                        st["reasons"][why] += 1
                        continue
                    write_demo(dout, f"demo_{next_id}", src, actions, rec, {
                        "aug_source_demo": n,                   # which demo it came from
                        "aug_object": name,                     # which object was moved
                        "aug_support": json.dumps(support),     # what it rests on
                        "aug_settled_pose": settled,            # its pose (pos + wxyz quat)
                    })
                    next_id += 1                                # next output id
                    total += len(actions)                       # step count
                    st["accepted"] += 1                         # accepted copies
                    st["objects"][name] += 1                    # which objects got moved
                    st["support"]["+".join(support)] += 1       # where they ended up
                    break
                else:                                           # all attempts rejected
                    st["reasons"]["gave_up"] += 1
        dout.attrs["num_demos"] = next_id                       # updated demo count
        dout.attrs["total"] = total                             # updated step count
        dout.attrs["aug_config"] = json.dumps(vars(args))       # how this file was made
    os.replace(tmp_path, out_path)                              # atomic publish of the finished file
    env.close()                                                 # free the sim
    st["seconds"] = round(time.time() - t0, 1)                  # elapsed time
    return st


def check_file(task):
    """Replay unperturbed demos; report success and max eef deviation from the recorded obs."""
    path, _, args = task                                        # unpack the work item
    env, instr = make_env(path)                                 # env for this task
    res = dict(file=Path(path).name, n=0, success=0, dev_cm=[])  # results
    with h5py.File(path, "r") as fin:
        din = fin["data"]                                       # data group
        for n in demo_names(din)[: args.check_replay]:          # first few demos
            src = din[n]                                        # demo group
            states, actions = src["states"][()], src["actions"][()]  # recorded states and actions
            ref = src["obs"]["ee_pos"][()]                      # recorded eef path (obs after each action)
            reset_to_demo(env, src.attrs["model_file"], states[0])  # scene + first state
            rec, _, dev = replay(env, None, states[0], actions, ref_eef=ref)  # plain replay
            res["n"] += 1                                       # replayed demos
            res["success"] += rec is not None                   # task predicate at the end
            res["dev_cm"].append(round(100 * dev, 2))           # max eef deviation (cm)
    env.close()                                                 # free the sim
    return res


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="~/cerebel/data/LIBERO-datasets/libero_goal")  # source HDF5 folder
    p.add_argument("--out_dir", default=None)                   # default: <data_dir>_objaug
    p.add_argument("--pattern", default="*.hdf5")               # which files to process
    p.add_argument("--copies", type=int, default=2)             # augmented copies per demo
    p.add_argument("--demos", type=int, default=0)              # only the first N demos per file (0 = all)
    p.add_argument("--max_attempts", type=int, default=20)      # resamples per copy before giving up
    p.add_argument("--tilt_max_deg", type=float, default=90.0)  # max initial tilt before dropping
    p.add_argument("--fixture_bias", type=float, default=0.5)   # prob. of sampling xy near a fixture
    p.add_argument("--fixture_sigma", type=float, default=0.05) # std (m) around the fixture center
    p.add_argument("--margin", type=float, default=0.05)        # workspace box margin (m)
    p.add_argument("--pos_tol", type=float, default=0.01)       # max object displacement during replay (m)
    p.add_argument("--rot_tol_deg", type=float, default=10.0)   # max object rotation during replay (deg)
    p.add_argument("--settle_max", type=int, default=3000)      # max physics steps for settling
    p.add_argument("--seed", type=int, default=0)               # global seed
    p.add_argument("--workers", type=int, default=10)           # parallel files
    p.add_argument("--no_original", dest="include_original", action="store_false")  # omit source demos
    p.add_argument("--check_replay", type=int, default=0)       # >0: only run the replay gate on N demos/file
    args = p.parse_args()                                       # parse
    args.data_dir = os.path.expanduser(args.data_dir)           # expand ~
    args.out_dir = os.path.expanduser(args.out_dir or args.data_dir.rstrip("/") + "_objaug")  # default output
    files = sorted(Path(args.data_dir).glob(args.pattern))      # input files
    if not files:
        raise SystemExit(f"no files matching {args.pattern} in {args.data_dir}")
    tasks = [(str(f), i, args) for i, f in enumerate(files)]    # one work item per file
    worker = check_file if args.check_replay else process_file  # gate or augmentation
    if not args.check_replay:
        os.makedirs(args.out_dir, exist_ok=True)                # output folder
    ctx = mp.get_context("spawn")                               # fresh interpreter per worker (safe with MuJoCo)
    with ctx.Pool(min(args.workers, len(tasks))) as pool:
        results = pool.map(worker, tasks)                       # run all files
    if args.check_replay:                                       # gate report
        for r in results:
            d = np.array(r["dev_cm"])                           # per-demo max deviations
            print(f"{r['file']}: success {r['success']}/{r['n']}, "
                  f"max eef dev median {np.median(d):.2f} cm, worst {d.max():.2f} cm")
        return
    for r in results:                                           # augmentation report
        print(f"\n{r['file']}  ({r['seconds']} s)")
        print(f"  instruction: {r['instruction']}")
        print(f"  targets: {r.get('targets')}  non-targets: {r.get('non_targets')}")
        print(f"  accepted {r['accepted']} / attempts {r['attempts']}")
        print(f"  rejections: {dict(r['reasons'].most_common())}")
        print(f"  moved objects: {dict(r['objects'])}")
        print(f"  resting on: {dict(r['support'].most_common())}")
    report = Path(args.out_dir) / "aug_report.json"             # machine-readable report
    with open(report, "w") as f:
        json.dump(results, f, indent=2, default=lambda x: dict(x) if isinstance(x, Counter) else str(x))
    print(f"\nreport: {report}")


if __name__ == "__main__":
    main()