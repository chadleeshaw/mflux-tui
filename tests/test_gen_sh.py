"""gen.sh's command line, checked against a stub mflux command."""

import os
import stat
import subprocess
from pathlib import Path

GEN = Path(__file__).resolve().parent.parent / "mflux_tui" / "gen.sh"


def run_gen(tmp_path, *args):
    stub = tmp_path / "bin" / "mflux-generate-fake"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$STUB_ARGS"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{stub.parent}:{os.environ['PATH']}", "STUB_ARGS": str(tmp_path / "args")}
    result = subprocess.run(["bash", str(GEN), *args], env=env, capture_output=True, text=True)
    argv = (tmp_path / "args").read_text().splitlines() if (tmp_path / "args").exists() else []
    return result, argv


def test_gen_sh_passes_all_options(tmp_path):
    result, argv = run_gen(tmp_path, "a [prompt]", "-c", "mflux-generate-fake", "-r", "org/repo", "-b", "base",
                           "-s", "42", "-w", "768", "-h", "1344", "-p", str(tmp_path / "steps"),
                           "-l", "x.safetensors", "-L", "0.5", "-n", "ugly", "-t", "4", "-o", str(tmp_path / "out"))
    assert result.returncode == 0
    assert result.stdout.strip().startswith(str(tmp_path / "out" / "base-"))
    assert result.stdout.strip().endswith("-s42.png")
    pairs = dict(zip(argv[::2], argv[1::2]))
    assert pairs["--model"] == "org/repo" and pairs["--base-model"] == "base"
    assert pairs["--prompt"] == "a [prompt]" and pairs["--seed"] == "42"
    assert (pairs["--width"], pairs["--height"]) == ("768", "1344")
    assert pairs["--negative-prompt"] == "ugly" and pairs["--steps"] == "4"
    assert pairs["--lora-paths"] == "x.safetensors" and pairs["--lora-scales"] == "0.5"
    assert pairs["--stepwise-image-output-dir"] == str(tmp_path / "steps")


def test_gen_sh_omits_optional_flags_by_default(tmp_path):
    result, argv = run_gen(tmp_path, "hi", "-c", "mflux-generate-fake", "-o", str(tmp_path / "out"))
    assert result.returncode == 0
    for flag in ("--steps", "--negative-prompt", "--lora-paths", "--stepwise-image-output-dir"):
        assert flag not in argv


def test_gen_sh_rejects_non_mflux_command_and_empty_prompt(tmp_path):
    assert run_gen(tmp_path, "hi", "-c", "rm")[0].returncode == 1
    assert run_gen(tmp_path, "")[0].returncode == 1


def test_gen_sh_output_dir_comes_from_env_unless_given(tmp_path, monkeypatch):
    monkeypatch.setenv("MFLUX_TUI_OUTPUT", str(tmp_path / "elsewhere"))
    result, _ = run_gen(tmp_path, "hi", "-c", "mflux-generate-fake")
    assert result.stdout.strip().startswith(str(tmp_path / "elsewhere" / ""))


def test_gen_sh_missing_mflux_command_says_how_to_install(tmp_path):
    result, _ = run_gen(tmp_path, "hi", "-c", "mflux-generate-not-installed")
    assert result.returncode == 127 and "uv tool install mflux" in result.stderr
