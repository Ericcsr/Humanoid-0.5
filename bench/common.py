"""Shared by the benchmarks: headless demo without Claude, stepping, sending keyframes, and the oracle used to compare action spaces
(it only uses what the policy is shown: measured TCP, arm angles, Jacobian)."""

import argparse

import numpy as np

from g1.locomanip import LocoManipDemo
from g1.robot import ArmIK, hand_frame
from g1.tracker import DT

STRIDE_MIN = 0.03


def make_demo(seed=0, record=False, scene="two", action="delta_eef", comp="task", model="sonnet-5.6"):
    """Loco-manipulation demo that the caller steps itself (no real time, no Claude thread)."""
    a = argparse.Namespace(
        mode="keyframe",
        action=action,
        comp=comp,
        model=model,
        effort="low",
        seed=seed,
        duration=0,
        task="x",
        queue_s=6.0,
        tag="",
        headless=record,
        keep_moving=False,
        script=[],
        scene=scene,
    )
    d = LocoManipDemo(a)
    d.realtime = False
    d._say = lambda s: None
    return d


def make(space, comp, seed=0, record=False):
    """One-table scene with the action-space oracle."""
    d = make_demo(seed, record, "one", space, comp)
    d.instr, d.instr_kfs = "x", []
    d.oracle = ArmIK(d.rob, "right")
    d.oracle._activate()
    return d


def camera(d, distance, elevation, azimuth):
    """External camera of a recorded run."""
    d.rob._grab()
    d.rob.cam.distance, d.rob.cam.elevation, d.rob.cam.azimuth = distance, elevation, azimuth


def strides(feet):
    """feet: (T, 4) left xy, right xy per control step -> displacements (cm) of each foot between two rests."""
    out = []
    for i in (0, 2):
        p = feet[:, i : i + 2]
        rest = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] / DT < 0.12
        last, k = None, 0
        while k < len(p):
            j = k
            while j < len(p) and rest[j]:
                j += 1
            if j - k >= 3:
                c = p[k:j].mean(0)
                if last is not None and np.linalg.norm(c - last) > STRIDE_MIN:
                    out.append(100 * float(np.linalg.norm(c - last)))
                last = c
            k = max(j, k + 1)
    return out


def run(d, sec):
    for _ in range(int(sec / DT)):
        d.control_step()


def observe(d):
    if d.arm:
        d.arm.on_observation(d.rob.d.qpos)


def send(d, kfs, settle=1.0):
    """Queue one reply and run until it is executed + settle."""
    for k in kfs:
        k = {"yaw": 0.0, "rp": [0, 0], "v": [0, 0], "j": {}, "frame": "world", **k}
        d._append(k, d.instr_id, blend_now=False)
    run(d, (d.queued_end() - d.k) * DT + settle)
    for _ in range(500):  # corrective steps of a walk
        if not d.walking():
            break
        d.control_step()


SHORT = [f"right_{n}" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def ik_at(d, qpos, p, R, seed):
    o = d.oracle
    keep = d.rob.d.qpos.copy()
    d.rob.d.qpos[:] = qpos
    q = o._best(np.asarray(p), R, [seed, o.q_rest])
    e = o.last_solve_err
    d.rob.d.qpos[:] = keep
    return q, e


def action(d, p, pelvis, memo, R=None):
    """Oracle action that should bring the right TCP to p. abs_joint: IK on the nominal commanded body, corrected by the
    error seen so far (the policy can do this from the reported TCP). rel_joint: one Jacobian step. delta_eef: difference."""
    d0, sp = d.rob.d, d.args.action
    R = hand_frame(0.0) if R is None else R
    tcp = d0.site_xpos[d.rob.tcp["right"]].copy()
    if sp == "delta_eef":
        return {"dhand": {"right": list(np.asarray(p) - tcp)}}
    if sp == "abs_joint":
        if memo.get("last") is not None and np.linalg.norm(memo["last"] - p) < 0.02:
            memo["off"] = memo["off"] + (np.asarray(p) - tcp)
        else:
            memo["off"] = np.zeros(3)
        memo["last"] = np.asarray(p).copy()
        full = d0.qpos.copy()
        full[:7] = [*pelvis[:2], 0.76, 1, 0, 0, 0]
        full[d.rob.jq] = d.rob.q0
        q, _ = ik_at(d, full, np.asarray(p) + (memo["off"] if d.args.comp != "task" else 0), R, d.oracle.q_rest)
        return {"j": dict(zip(SHORT, q))}
    q = d0.qpos[d.rob.jq[d.arm.idx["right"]]].copy()
    jp, jr = d.arm.jacobian(d0.qpos, "right")
    Rc = d0.site_xmat[d.rob.tcp["right"]].reshape(3, 3)
    er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
    A = np.vstack([jp, 0.15 * jr])
    b = np.concatenate([np.asarray(p) - tcp, 0.15 * er])
    dq = A.T @ np.linalg.solve(A @ A.T + 0.03**2 * np.eye(6), b)
    m = np.abs(dq).max()
    dq *= min(1, 0.6 / max(m, 1e-9))  # a sensible policy limits a linear step
    return {"dj": dict(zip(SHORT, dq))}
