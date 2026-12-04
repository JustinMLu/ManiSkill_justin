"""Roll out an ACT policy trained by train.py in its ManiSkill task and report the success rate.

    python scripts/act/play.py                           # 10 episodes, videos saved next to the checkpoint
    python scripts/act/play.py --episodes 100 --no-video
"""

import argparse
from pathlib import Path

import gymnasium as gym
import torch
from lerobot.policies.act import ACTPolicy
from lerobot.processor import load_pretrained_policy_processors

import mani_skill.envs  # noqa: F401  (registers the ManiSkill tasks with gymnasium)
from mani_skill.utils.wrappers import RecordEpisode

STATE, ENV_STATE = "observation.state", "observation.environment_state"
DEFAULT_CKPT = Path(__file__).parent / "outputs" / "PlugCharger-v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--env-id", default="PlugCharger-v1")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300, help="episode time limit")
    parser.add_argument("--seed", type=int, default=10_000, help="first episode seed; the demos use seeds below 2000")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    policy = ACTPolicy.from_pretrained(args.ckpt)
    preprocessor, postprocessor = load_pretrained_policy_processors(args.ckpt)
    robot_state_dim = policy.config.robot_state_feature.shape[0]

    env = gym.make(
        args.env_id,
        obs_mode="state",
        control_mode=args.control_mode,
        render_mode="rgb_array",
        max_episode_steps=args.max_steps,
    )
    if args.video:
        env = RecordEpisode(env, output_dir=str(args.ckpt / "videos"), save_trajectory=False, video_fps=20)

    successes = 0
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        policy.reset()
        done = False
        while not done:
            batch = preprocessor({STATE: obs[:, :robot_state_dim], ENV_STATE: obs[:, robot_state_dim:]})
            action = postprocessor(policy.select_action(batch))
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated | truncated)
        success = bool(info["success"])
        successes += success
        print(f"episode {episode:>3}  seed {args.seed + episode}  steps {int(info['elapsed_steps']):>3}  success {success}")
    env.close()

    print(f"success rate: {successes}/{args.episodes} = {successes / args.episodes:.0%}")
    if args.video:
        print(f"videos in {args.ckpt / 'videos'}")


if __name__ == "__main__":
    main()
