import torch

from scripts.train_selector_oof_models import (
    _patch_training_options,
    _training_command,
)


def test_patch_training_options_enable_disk_cache():
    options = _patch_training_options()
    assert "--patch-cache" in options
    assert "--amp" in options
    assert options[options.index("--patch-validation-every") + 1] == "50"
    assert options[options.index("--full-validation-every") + 1] == "5"


def test_training_command_starts_new_run_without_overwriting(tmp_path):
    output = tmp_path / "coarse" / "fold-0"
    command = _training_command(
        tmp_path,
        output,
        checkpoint_name="best_dice.pt",
        latest_name="last.pt",
        module="src.training.train_coarse_unet",
        options=["--epochs", "50"],
    )

    assert command is not None
    assert command[-2:] == ["--output-dir", str(output)]


def test_training_command_resumes_from_latest_checkpoint(tmp_path):
    output = tmp_path / "patch" / "fold-0"
    output.mkdir(parents=True)
    latest = output / "latest.pt"
    torch.save({"epoch": 5}, latest)

    command = _training_command(
        tmp_path,
        output,
        checkpoint_name="best.pt",
        latest_name="latest.pt",
        module="src.training.train_patch_unet",
        options=["--epochs", "50"],
    )

    assert command is not None
    resume_index = command.index("--resume")
    assert command[resume_index:resume_index + 2] == ["--resume", str(latest)]
    assert command[-2:] == ["--output-dir", str(output)]


def test_training_command_skips_completed_checkpoint(tmp_path):
    output = tmp_path / "patch" / "fold-0"
    output.mkdir(parents=True)
    (output / "best.pt").touch()
    torch.save({"epoch": 50}, output / "latest.pt")

    assert _training_command(
        tmp_path,
        output,
        checkpoint_name="best.pt",
        latest_name="latest.pt",
        module="src.training.train_patch_unet",
        options=["--epochs", "50"],
    ) is None


def test_training_command_resumes_when_best_checkpoint_is_from_partial_run(tmp_path):
    output = tmp_path / "patch" / "fold-0"
    output.mkdir(parents=True)
    latest = output / "latest.pt"
    torch.save({"epoch": 5}, latest)
    (output / "best.pt").touch()

    command = _training_command(
        tmp_path,
        output,
        checkpoint_name="best.pt",
        latest_name="latest.pt",
        module="src.training.train_patch_unet",
        options=["--epochs", "50"],
    )

    assert command is not None
    resume_index = command.index("--resume")
    assert command[resume_index:resume_index + 2] == ["--resume", str(latest)]
    assert command[-2:] == ["--output-dir", str(output)]


def test_training_command_rejects_nonresumable_partial_output(tmp_path):
    output = tmp_path / "coarse" / "fold-0"
    output.mkdir(parents=True)
    (output / "settings.yaml").touch()

    try:
        _training_command(
            tmp_path,
            output,
            checkpoint_name="best_dice.pt",
            latest_name="last.pt",
            module="src.training.train_coarse_unet",
            options=["--epochs", "50"],
        )
    except FileExistsError as error:
        assert "Inspect it before continuing" in str(error)
    else:
        raise AssertionError("Expected incomplete output to be rejected")
