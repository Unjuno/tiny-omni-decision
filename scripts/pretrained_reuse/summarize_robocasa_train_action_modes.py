"""Summarize typed action commands from a retained TRAIN-only audit cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.pretrained_reuse.audit_robocasa_train_action_quality import (
    summarize_retained_action_modes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_retained_action_modes(args.audit_result, args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "gripper_close_command_counts": result["gripper_close_command_counts"],
                "within_episode_command_transitions": result["within_episode_command_transitions"],
                "episodes_with_both_commands": result["episodes_with_both_commands"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
