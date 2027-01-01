"""Keyframe in-betweening for the G1 with NVIDIA MotionBricks (GR00T-WholeBodyControl/motionbricks), on CPU.

inbetween(context_qpos, target_qpos, num_tokens) -> dense G1 qpos at 30 Hz that starts from the 4-frame context and
reaches the 4-frame target keyframe after num_tokens*4 frames (num_tokens in [6, 16] -> 0.8-2.13 s; None = let
the root model choose the duration). Feature construction mirrors full_agent._generate_inbetween_frames with
target_root_realignment / source_root_realignment / force_canonicalization, except that the target joint transforms
come from an arbitrary G1 qpos instead of the style clip library.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch as t

from g1.motion_utils import resample, slerp
from g1.paths import THIRD_PARTY

# torch>=2.12 removed TorchScript; MotionBricks only uses @torch.jit.script as a decorator -> run eagerly instead
if not hasattr(t.jit, "script"):
    t.jit.script = lambda fn=None, *a, **k: fn

MB = os.path.join(THIRD_PARTY, "gr00t", "motionbricks")
sys.path.insert(0, MB)

from motionbricks.exp_setup.experiment import test as _load_models
from motionbricks.motion_backbone.demo.full_agent import full_navigation_agent
from motionbricks.motion_backbone.inference.motion_inference import motion_inference
from motionbricks.motionlib.core.utils.rotations import matrix_to_cont6d

FPS = 30.0
NF = 4  # frames per token


class MBInbetween:
    def __init__(self, device="cpu", threads=8, skip_ending_target_cond=False):
        t.set_num_threads(threads)
        args = argparse.Namespace(
            result_dir=os.path.join(MB, "out"),
            data_root=os.path.join(MB, "datasets"),
            explicit_dataset_folder=None,
            EXP=None,
            return_model_configs=True,
            return_dataloader=False,
        )
        if not t.cuda.is_available():  # saved configs say accelerator=gpu; make the one set_device call a no-op on CPU
            t.cuda.set_device = lambda *a, **k: None
            if not getattr(t.load, "_cpu_mapped", False):  # checkpoints were saved on CUDA: map to CPU (weights_only stays True)
                _orig_load = t.load

                def _load_cpu(*a, **k):
                    k.setdefault("map_location", "cpu")
                    k.setdefault("weights_only", True)
                    return _orig_load(*a, **k)

                _load_cpu._cpu_mapped = True
                t.load = _load_cpu
        cwd = os.getcwd()
        os.chdir(MB)  # the repo resolves some config paths relative to its root
        try:
            models, confs = _load_models(args)
            for name in ("pose", "root"):
                sd = t.load(confs[name].ckpt_path, map_location="cpu", weights_only=True)["state_dict"]
                models[name].load_state_dict(sd)
            self.inf = motion_inference(models, models["pose"].args, device=device)
            self.agent = full_navigation_agent(
                self.inf,
                None,
                device=device,
                skeleton_xml=os.path.join(MB, "assets", "skeletons", "g1", "g1.xml"),
                clips="G1",
                ckpt_path=os.path.join(MB, "out", "G1-clip.ckpt"),
                skip_ending_target_cond=skip_ending_target_cond,
            ).to(device)
        finally:
            os.chdir(cwd)
        self.device = device
        self.min_tokens, self.max_tokens = self.inf._args["min_tokens"], self.inf._args["max_tokens"]
        self.skip_ending = skip_ending_target_cond
        self.times = []

    @t.no_grad()
    def inbetween(self, context_qpos, target_qpos, num_tokens=None):
        """context_qpos, target_qpos: (4, 36) G1 MuJoCo qpos (wxyz root quat) at 30 Hz, world frame.
        Returns (dense_qpos (N, 36) world frame at 30 Hz, N). Frame 0 ~ context frame 0."""
        t0 = time.time()
        ag, dev = self.agent, self.device
        ctx = t.as_tensor(np.asarray(context_qpos), dtype=t.float32, device=dev)[None].clone()
        tgt = t.as_tensor(np.asarray(target_qpos), dtype=t.float32, device=dev)[None].clone()
        inp = {"context_mujoco_qpos": ctx, "movement_direction": t.zeros(1, 3, device=dev), "facing_direction": t.zeros(1, 3, device=dev)}
        ag._canonicalize_mujoco_qpos(inp)  # canonicalizes the context in place, stores the first-frame transform
        # apply the SAME canonicalization to the target keyframe
        from motionbricks.geometry.quaternions import matrix_to_quaternion
        from motionbricks.motion_backbone.demo.full_agent import angle_to_Z_rotation_matrix
        from motionbricks.motionlib.core.utils.rotations import quaternion_to_matrix

        R0 = angle_to_Z_rotation_matrix(inp["first_frame_heading_angle"]).transpose(-2, -1)
        p0 = inp["first_frame_position"]
        tgt[:, :, :3] = t.matmul(R0[:, None], (tgt[:, :, :3] - p0[:, None])[..., None])[..., 0]
        tgt[:, :, 3:7] = matrix_to_quaternion(t.matmul(R0[:, None], quaternion_to_matrix(tgt[:, :, 3:7])))

        cgp, cgr = ag._converter.convert_mujoco_qpos_to_motion_transforms(inp["context_mujoco_qpos"])
        tgp, tgr = ag._converter.convert_mujoco_qpos_to_motion_transforms(tgt)
        fps = FPS
        # ---- context (identical to full_agent._generate_inbetween_frames)
        c_root = cgp[:, :, 0, :]
        c_ang = t.atan2(cgr[:, :, 0, 0, 2], cgr[:, :, 0, 2, 2])
        c_glob = t.cat([c_root, t.cos(c_ang)[..., None], t.sin(c_ang)[..., None]], -1)
        c_loc = t.zeros(1, NF, 4, device=dev)
        c_loc[:, : NF - 1, 0] = (((c_ang[:, 1:] - c_ang[:, :-1] + t.pi) % (2 * t.pi)) - t.pi) * fps
        c_loc[:, : NF - 1, 1:3] = (c_root[:, 1:, [0, 2]] - c_root[:, :-1, [0, 2]]) * fps
        c_loc[:, : NF - 1, 3] = c_glob[:, : NF - 1, 1]
        jp = cgp.clone()[:, :, 1:, :]
        jp[..., 0] -= cgp[:, :, :1, 0]
        jp[..., 2] -= cgp[:, :, :1, 2]
        c_pose = t.cat([jp.reshape(1, NF, -1), matrix_to_cont6d(cgr).reshape(1, NF, -1)], -1)
        # ---- target keyframe from an arbitrary qpos (root xz removed from the joints, like the context)
        g_root = tgp[:, :, 0, :]
        g_ang = t.atan2(tgr[:, :, 0, 0, 2], tgr[:, :, 0, 2, 2])
        g_glob = t.cat([g_root, t.cos(g_ang)[..., None], t.sin(g_ang)[..., None]], -1)
        g_loc = t.zeros(1, NF, 4, device=dev)
        g_loc[:, : NF - 1, 0] = (((g_ang[:, 1:] - g_ang[:, :-1] + t.pi) % (2 * t.pi)) - t.pi) * fps
        g_loc[:, : NF - 1, 1:3] = (g_root[:, 1:, [0, 2]] - g_root[:, :-1, [0, 2]]) * fps
        g_loc[:, -1, 0:3] = g_loc[:, -2, 0:3]
        g_loc[:, :, 3] = g_glob[:, :, 1]
        tj = tgp.clone()[:, :, 1:, :]
        tj[..., 0] -= tgp[:, :, :1, 0]
        tj[..., 2] -= tgp[:, :, :1, 2]
        g_pose = t.cat([tj.reshape(1, NF, -1), matrix_to_cont6d(tgr).reshape(1, NF, -1)], -1)
        loc = t.cat([c_loc, g_loc], 1)
        glob = t.cat([c_glob, g_glob], 1)
        pose = t.cat([c_pose, g_pose], 1)
        has_g = t.ones_like(glob[:, :, 0], dtype=t.bool)
        has_l = t.ones_like(loc[:, :, 0], dtype=t.bool)
        has_p = t.ones_like(pose[:, :, 0], dtype=t.bool)
        has_l[:, NF - 1] = False
        masked = self.inf._root_model.backbone_net.MASKED_NUM_TOKENS
        allowed = None
        if num_tokens is not None:
            num_tokens = int(np.clip(num_tokens, self.min_tokens, self.max_tokens))
            allowed = t.zeros(1, self.max_tokens - self.min_tokens + 1, dtype=t.int64, device=dev)
            allowed[0, num_tokens - self.min_tokens] = 1
        cfg = {
            "num_inference_step": 1,
            "smooth_root_traj": False,
            "allow_pred_out_of_reach_num_tokens": False,
            "pose_token_sampling_use_argmax": True,
            "skip_ending_target_cond": self.skip_ending,
        }
        feats, ntok = self.inf.predict(
            glob, has_g, loc, has_l, pose, has_p, t.full([1], masked).int().to(dev), config=cfg, info={}, allowed_pred_num_tokens=allowed
        )
        q = ag._converter.convert_motion_features_to_mujoco_qpos(feats, ag._motion_rep, False)
        q[:, :, 3:7] = q[:, :, 3:7][:, :, [3, 0, 1, 2]].clone()
        inp["mujoco_qpos"] = q
        q = ag._uncanonicalize_mujoco_qpos(inp)
        n = int(NF * ntok.view(-1)[0].item())
        out = q[0, :n].cpu().numpy().astype(float)
        # blend the first frames with the context (as the demo does) for a seamless join
        blend = np.linspace(0.3, 0.7, NF)[:, None]
        raw = np.asarray(context_qpos, float)
        out[:NF, :3] = raw[:, :3] * (1 - blend) + out[:NF, :3] * blend
        out[:NF, 7:] = raw[:, 7:] * (1 - blend) + out[:NF, 7:] * blend
        self.times.append(time.time() - t0)
        return out, n


class KeyframeChain:
    """50 Hz G1 reference built by chaining MotionBricks in-betweens between successive target keyframes."""

    def __init__(self, mb, init_qpos):
        self.mb, self._resample = mb, resample
        self.q = [np.asarray(init_qpos, float).copy()] * 8  # 50 Hz frames
        self.segments = []

    def _context(self, k_from):
        """4 frames at 30 Hz ending at 50 Hz frame k_from (linear/slerp interpolation)."""
        out = []
        for j in range(4):
            f = k_from - (3 - j) * (50.0 / 30.0)
            i = int(np.clip(np.floor(f), 0, len(self.q) - 1))
            i1 = min(i + 1, len(self.q) - 1)
            a = float(np.clip(f - i, 0, 1))
            q = (1 - a) * self.q[i] + a * self.q[i1]
            q[3:7] = slerp(self.q[i][3:7], self.q[i1][3:7], a)
            out.append(q)
        return np.array(out)

    def reference(self, lo=0, hi=None):
        """Reference over frames lo..hi (a short window keeps the control step's cost constant in long sessions)."""
        from g1.tracker import Reference

        q = np.array(self.q[lo:hi])
        return Reference(q[:, 0:3], q[:, 3:7], q[:, 7:])
