# Humanoid-0.5

**Fluid agentic humanoid control needs a System 0.5.**

A general agent (System 2) can decide what a humanoid should do, but answers in seconds. A motion tracker (System 0) keeps the
body balanced 50 times a second, but only follows continuous, sensible motion. Humanoid-0.5 is the layer between them: it turns
sparse **keyframes** into fluid motion and corrects hands, strides and squats from measurements. It sees no images, does not know
the task, and is not trained.

```
  System 2                       System 0.5                          System 0
  Claude  ── keyframes ──►  MotionBricks in-betweening  ── motion ──►  SuperMimic tracker ──► Unitree G1 (MuJoCo)
  cameras + state               ▲ strides, squats                      50 Hz                      ▲
  6–11 s per reply  ── hands ─► controllers on measured state, 50 Hz ──────────── arm motors ─────┘
```

In every reply Claude addresses System 0.5 in one of two ways: **hands** (displacements of the grippers, for anything that touches
objects) or **body** (free full-body keyframes, to wave, dance or exercise).

**[Project page with videos](https://ericcsr.github.io/Humanoid-0.5/)** · [technical report](report/report.pdf) · [method video](docs/media/method.mp4)

## Results

Claude in the loop, working from the robot's own cameras (click for the video):

| | |
|---|---|
| [![Two hands](docs/media/two.jpg)](docs/media/two.mp4)<br>"put the red cube on the green disk and the yellow cube on the pink disk" | [![Celebrate](docs/media/cheer.jpg)](docs/media/cheer.mp4)<br>"pick up the green can, lift it high and celebrate, then put it on the pink disk" |
| [![Low table](docs/media/low.jpg)](docs/media/low.mp4)<br>"put the pink can on the purple disk" | [![Wave](docs/media/place.jpg)](docs/media/place.mp4)<br>"wave, then put the red cube on the green disk" |

These are single runs; how often Claude succeeds has not been measured. System 0.5 has been, with a scripted
policy in Claude's place, on layouts not used for tuning:

| | Normal tables | Low table (squat) | Two hands |
|---|---|---|---|
| with System 0.5 | **30/30** commands | 57/60 | 58/60 |
| interpolation instead of MotionBricks | 22/30, half the speed | – | – |
| without: keyframes straight to the tracker | **1/30** | – | – |

![The same command without and with System 0.5](docs/media/without.jpg)

Telling the hand how far to move ("delta end-effector") is the best way to command the arm, and gripper feedback rescues
absolute joint angles:

![Successful placements per action space and compensation](docs/media/action_spaces.svg)

What a keyframe is: for "wave", Claude wrote only the five coloured poses; the grey robot executes the motion in between.

![Five keyframes and the resulting motion](docs/media/keyframes.jpg)

## Run

```sh
.venv/bin/python loco_gui.py --policy claude          # cameras only, pick & place + free motion, $0.1–0.3 per instruction
.venv/bin/python loco_gui.py                          # scripted policy: free, understands pick & place phrases only, uses simulator positions
.venv/bin/python text2motion_gui.py                   # text-to-motion without tables
./run_viewer.sh                                       # the same in the MuJoCo viewer (macOS)
.venv/bin/python -m g1.locomanip --mode keyframe --action delta_eef --scene two --model sonnet-5.6 --task "..."   # no window, records results/*.mp4
```

Type into the window, for example: `put the red cube on the green disk and the yellow cube on the pink disk`,
`put the blue cube on the orange disk` (squats at the low table), `wave, then bring the green can to table 1`.
A new instruction interrupts the current one. `--seed N` changes the layout, `--walk-speed` the stride, `--model` the Claude model.

## Setup

Python 3.11, no GPU needed; one simulation takes ~2 GB of memory and runs in real time on an Apple-silicon laptop.

```sh
uv venv -p 3.11 .venv && uv pip install -p .venv -r requirements.txt
mkdir -p third_party/ckpt

# robot model
git clone https://github.com/mujocolab/mjlab third_party/mjlab && git -C third_party/mjlab checkout 8bb2bc9

# MotionBricks code + checkpoints (~2.2 GB, Git LFS)
git clone https://github.com/NVlabs/GR00T-WholeBodyControl third_party/gr00t
cd third_party/gr00t && git checkout 1e1ec4f && git lfs pull --include="motionbricks/out/**" --exclude="" && cd ../..

# tracker: download the checkpoint from the release e8-boneseed-100k of github.com/CuboiLeo/SuperMimic-Reproduced, then
.venv/bin/python -m tools.export_policy path/to/e8_boneseed_ckpt_0100000.pt
```

The Claude policy calls the [Claude Code](https://claude.com/claude-code) command line (`claude`), so it needs a working login.
If yours needs extra environment variables, copy `claude_env.example.json` to `claude_env.json`. Model ids are in `MODELS`
in `g1/text2motion.py` (Bedrock-style; change them if you use the Claude API directly).

## Code

| | |
|---|---|
| `g1/tracker.py` | SuperMimic policy and its MuJoCo training setup, on CPU |
| `g1/inbetween.py` | MotionBricks: motion between two keyframes |
| `g1/text2motion.py` | real-time loop: Claude calls, keyframe queue, blending, continuation while Claude thinks |
| `g1/robot.py` | G1 with grippers and cameras, tables and objects, arm inverse kinematics and motor override |
| `g1/action_space.py` | arm action spaces (abs_joint, rel_joint, delta_eef) × error compensation (none, joint, task) |
| `g1/locomanip.py` | loco-manipulation: closed-loop walks, squats, carrying, what Claude sees |
| `g1/body_interface.py` | free full-body keyframes and the hand-over to and from the hand interface |
| `g1/skills.py` | scripted pick & place policy and its command parser |
| `g1/prompts.py` | every prompt |
| `g1/gui.py`, `g1/locomanip_gui.py` | windows |
| `bench/` | benchmarks (below); `tools/` records and renders runs, makes the method video, traces single runs, exports the tracker policy |
| `report/` | report source, data and figure script |
| `docs/` | project page |
| `archive/` | earlier experiments and old versions, kept for reference; not maintained, not in git |

## Benchmarks

No Claude calls unless stated. Runs are deterministic per seed; use seeds you have not tuned on.

```sh
.venv/bin/python -m bench.suite regular --seeds 900-909 -j 5      # also: low, pair, dual, body, gait, walk
.venv/bin/python -m bench.suite pick --space rel_joint --comp joint --seeds 900-909
.venv/bin/python -m bench.commands 900 "pick up the pink can" "put it on the green disk"     # one run; VID=out.mp4 records it
.venv/bin/python -m bench.route                                    # does Claude pick the right interface? 15 calls, ~$0.4
```

Videos like those on the project page are recorded as states first and rendered afterwards from any camera:

```sh
.venv/bin/python -m tools.record runs/wave claude 3 "wave, then put the red cube on the green disk"     # costs ~$0.15
.venv/bin/python -m tools.render runs/wave wave.mp4 --speed 3 --instruction "wave, then put the red cube on the green disk"
```

## Known limits

- The robot stands still while Claude thinks and cannot react between two looks: System 0.5 does not replace a System 1.
- Getting up after a fall does not work in the table scene.
- Walking is slow (0.3 m/s) and sideways steps still stop and go.
- About 1 command in 20 fails at the low table, usually because the can slips or is knocked over.
- The scripted policy reads object positions from the simulator; only the Claude policy works from the cameras.
- Claude takes 6–11 s per reply, so reactions to something unexpected are slow.

## Citation

```bibtex
@techreport{chen2026humanoid05,
  title  = {Humanoid-0.5: Fluid Agentic Humanoid Control Needs a System 0.5},
  author = {Chen, Sirui},
  year   = {2026},
  url    = {https://github.com/Ericcsr/Humanoid-0.5}
}
```

This project stands on the following work; please cite it as well if you use the corresponding part.

```bibtex
@article{wang2026motionbricks,
  title   = {MotionBricks: Scalable Real-Time Motions with Modular Latent Generative Model and Smart Primitives},
  author  = {Wang, Tingwu and Dionne, Olivier and De Ruyter, Michael and Minor, David and Rempe, Davis and Zhao, Kaifeng and Petrovich, Mathis and Yuan, Ye and Li, Chenran and Luo, Zhengyi and Robison, Brian and Blackwell, Xavier and Antoniazzi, Bernardo and Peng, Xue Bin and Zhu, Yuke and Yuen, Simon},
  journal = {arXiv preprint arXiv:2604.24833},
  year    = {2026}
}
@article{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026}
}
@misc{liu2026supermimicreproduced,
  title  = {SuperMimic-Reproduced},
  author = {Liu, Yuxi},
  year   = {2026},
  url    = {https://github.com/CuboiLeo/SuperMimic-Reproduced}
}
@article{zakka2026mjlab,
  title   = {mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning},
  author  = {Zakka, Kevin and Liao, Qiayuan and Yi, Brent and Le Lay, Louis and Sreenath, Koushil and Abbeel, Pieter},
  journal = {arXiv preprint arXiv:2601.22074},
  year    = {2026}
}
@inproceedings{todorov2012mujoco,
  title     = {MuJoCo: A Physics Engine for Model-Based Control},
  author    = {Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2012}
}
```

## Licence

[MIT](LICENSE), © 2026 Sirui Chen. The policy network in `g1/tracker.py` is re-implemented from SuperMimic-Reproduced
(MIT, © 2026 Yuxi Liu).

The downloads in Setup are not included here and keep their own licences. MotionBricks: code Apache 2.0, weights NVIDIA Open
Model License. mjlab: Apache 2.0. SuperMimic-Reproduced: MIT.
