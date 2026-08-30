import sys
import warnings
from pathlib import Path

from litgpt.utils import CLI


def parser_commands() -> list[str]:
    return [
        "download",
        "chat",
        "finetune",
        "finetune_lora",
        "finetune_full",
        "finetune_adapter",
        "finetune_adapter_v2",
        "pretrain",
        "generate",
        "generate_full",
        "generate_adapter",
        "generate_adapter_v2",
        "generate_sequentially",
        "generate_speculatively",
        "generate_tp",
        "convert_to_litgpt",
        "convert_from_litgpt",
        "convert_pretrained_checkpoint",
        "merge_lora",
        "evaluate",
        "serve",
        "validate",
    ]


def save_hyperparameters(
    function: callable,
    checkpoint_dir: Path,
    known_commands: list[str] | None = None,
) -> None:
    """Captures the CLI parameters passed to `function` without running `function` and saves them to the checkpoint."""
    from jsonargparse import capture_parser

    # Strip the top-level CLI subcommand to parse the function arguments.
    if known_commands is None:
        known_commands = parser_commands()
    args = sys.argv[1:]
    is_known_command = bool(args) and args[0] in known_commands
    if is_known_command:
        args = args[1:]

    parser = capture_parser(lambda: CLI(function))
    try:
        config = parser.parse_args(args)
    except SystemExit as ex:
        if is_known_command or ex.code == 0:
            raise
        warnings.warn("Skipping hyperparameter saving because the current command line arguments could not be parsed.")
        return
    parser.save(config, checkpoint_dir / "hyperparameters.yaml", overwrite=True)
