# real2sim2real

Pick-and-place with an AgileX PiPER arm in a digital twin of a real room, all on one laptop (RTX 4060, 8 GB).

1. Capture a room with an iPhone, train a 3D Gaussian Splatting scene and load it into Isaac Sim.
2. Record demonstrations with a scripted IK expert.
3. Train SmolVLA and a La-JEPA-style policy, then evaluate them in simulation.

## Results

Task: put the object named in the instruction into the tray. Success rate on unseen layouts:

| Policy | Plain background | Captured room |
|---|---|---|
| SmolVLA (fine-tuned) | 54% | 40% |
| La-JEPA-style (own implementation) | 78% | 66% |

Not yet tested on a real robot.

## Layout

```
piper_pickplace/  simulation package: env, robot, expert, objects, room
scripts/          Isaac Sim entry points: run, record, evaluate
tools/            dataset conversion, policy server, room capture, figures
lajepa/           La-JEPA-style policy
env_checks/       environment checks
docs/             notes (Japanese)
```

## Requirements

- Isaac Sim 6.2 and Isaac Lab 3.0
- In `third_party/`: [piper_isaac_sim](https://github.com/agilexrobotics/piper_isaac_sim), [3dgrut](https://github.com/nv-tlabs/3dgrut), [vjepa2](https://github.com/facebookresearch/vjepa2)
- LeRobot 0.7.0 for SmolVLA

The captured room, datasets and checkpoints are not included.

## Quick start

```bash
python scripts/run_expert.py --episodes 20 --out runs/expert_check
python scripts/record_multi_object_demos.py --episodes 600 --out runs/demos --headless
python tools/lerobot_dataset.py convert --raw runs/demos --root runs/dataset --size 320 240
python tools/serve_lerobot_policy.py --ckpt <checkpoint> &
python scripts/eval_multi_object_policy.py --episodes 100 --seed 2000 --out runs/eval --headless
```

## License

MIT
