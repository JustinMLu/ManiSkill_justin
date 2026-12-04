"""Behavior-clone ManiSkill demonstrations with LeRobot's Action Chunking Transformer (ACT).

State observations only. Expects a demo file replayed with `-o state`, e.g.

    python -m mani_skill.trajectory.replay_trajectory \
        --traj-path ~/.maniskill/demos/PlugCharger-v1/motionplanning/trajectory.h5 \
        --save-traj -o state --use-env-states --num-envs 10

    python scripts/act/train.py
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act import ACTConfig, ACTPolicy, make_act_pre_post_processors

# ManiSkill's flat state vector starts with the robot's joint positions and velocities (9 + 9 for the Panda).
# ACT takes that part as "observation.state" and everything after it as "observation.environment_state".
ROBOT_STATE_DIM = 18
STATE, ENV_STATE = "observation.state", "observation.environment_state"
DEFAULT_DEMOS = "~/.maniskill/demos/PlugCharger-v1/motionplanning/trajectory.state.pd_joint_pos.physx_cpu.h5"
DEFAULT_OUT = Path(__file__).parent / "outputs" / "PlugCharger-v1"


def load_demos(path: Path, chunk_size: int):
    """Returns one training sample per timestep: the observation and the next `chunk_size` actions."""
    obs, actions, is_pad = [], [], []
    with h5py.File(path, "r") as f:
        for traj in f.values():
            a = traj["actions"][:]
            # chunks running past the end of the episode repeat the last action and are masked out of the loss
            idx = np.arange(len(a))[:, None] + np.arange(chunk_size)[None, :]
            obs.append(traj["obs"][:-1])  # drop the final observation, it has no action
            actions.append(a[np.minimum(idx, len(a) - 1)])
            is_pad.append(idx >= len(a))
    return (
        torch.from_numpy(np.concatenate(obs)),
        torch.from_numpy(np.concatenate(actions)),
        torch.from_numpy(np.concatenate(is_pad)),
    )


def mean_std(x: torch.Tensor):
    x = x.reshape(-1, x.shape[-1])
    # some observation dims are constant; the clamp keeps normalization from amplifying float noise
    return {"mean": x.mean(0), "std": x.std(0).clamp(min=1e-3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", type=Path, default=Path(DEFAULT_DEMOS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    obs, actions, is_pad = load_demos(args.demos.expanduser(), args.chunk_size)
    obs, actions, is_pad = obs.to(device), actions.to(device), is_pad.to(device)
    print(f"{len(obs)} samples, obs dim {obs.shape[-1]}, action dim {actions.shape[-1]}")

    config = ACTConfig(
        input_features={
            STATE: PolicyFeature(FeatureType.STATE, (ROBOT_STATE_DIM,)),
            ENV_STATE: PolicyFeature(FeatureType.ENV, (obs.shape[-1] - ROBOT_STATE_DIM,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (actions.shape[-1],))},
        normalization_mapping={k: NormalizationMode.MEAN_STD for k in ("STATE", "ENV", "ACTION")},
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        device=device,
    )
    policy = ACTPolicy(config).to(device)
    stats = {
        STATE: mean_std(obs[:, :ROBOT_STATE_DIM]),
        ENV_STATE: mean_std(obs[:, ROBOT_STATE_DIM:]),
        "action": mean_std(actions),
    }
    preprocessor, postprocessor = make_act_pre_post_processors(config, dataset_stats=stats)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    policy.train()
    for step in range(1, args.steps + 1):
        i = torch.randint(len(obs), (args.batch_size,), device=device)
        batch = preprocessor(
            {
                STATE: obs[i, :ROBOT_STATE_DIM],
                ENV_STATE: obs[i, ROBOT_STATE_DIM:],
                "action": actions[i],
                "action_is_pad": is_pad[i],
            }
        )
        loss, info = policy(batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        if step % 500 == 0:
            print(f"step {step:>6}  loss {loss.item():.4f}  " + "  ".join(f"{k} {v:.4f}" for k, v in info.items()))
        if step % 5000 == 0 or step == args.steps:
            policy.save_pretrained(args.out)
            preprocessor.save_pretrained(args.out)
            postprocessor.save_pretrained(args.out)

    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
