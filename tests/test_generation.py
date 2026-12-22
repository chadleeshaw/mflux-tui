"""Parsing gen.sh's progress output."""

import asyncio

import pytest

from mflux_tui import generation


@pytest.mark.parametrize("frame,groups", [
    (" 38%|███  | 3/8 [00:19<00:31,  6.3s/it]", ("3", "8", "00:31")),
    ("  0%|     | 0/8 [00:00<?, ?it/s]", ("0", "8", "?")),
])
def test_tqdm_pattern_captures_step_total_and_eta(frame, groups):
    assert generation.TQDM_PROGRESS.search(frame).groups() == groups


def test_tqdm_pattern_ignores_other_output():
    assert generation.TQDM_PROGRESS.search("Loading weights 12/40 files") is None


def test_parse_progress():
    assert generation.parse_progress(" 38%|███  | 3/8 [00:19<00:31,  6.3s/it]") == generation.Progress(3, 8, "00:31")
    assert generation.parse_progress("  0%|     | 0/8 [00:00<?, ?it/s]") == generation.Progress(0, 8, None)
    assert generation.parse_progress("Loading weights") is None


def stub_gen(tmp_path, monkeypatch, script):
    stub = tmp_path / "gen.sh"
    stub.write_text("#!/bin/sh\n" + script)
    stub.chmod(0o755)
    monkeypatch.setattr(generation, "GEN", stub)


def collect(run):
    async def frames():
        return [frame async for frame in run.frames()]
    return frames()


def test_generation_streams_frames_and_remembers_the_saved_path(tmp_path, monkeypatch):
    stub_gen(tmp_path, monkeypatch, 'printf "loading\\n  0%%| | 1/2 [00:01<00:01]\\r  50%%| | 2/2 [00:02<?]\\r\\n"; echo /out/a.png\n')

    async def scenario():
        run = await generation.Generation.start(["prompt"], tmp_path)
        frames = await collect(run)
        await run.proc.wait()
        run.cleanup()
        return run, frames

    run, frames = asyncio.run(scenario())
    assert [generation.parse_progress(f) is not None for f in frames] == [False, True, True, False]
    assert run.last_line == "/out/a.png" and not run.cancelled and not run.steps_dir.exists()


def test_generation_cancel_stops_the_process_group(tmp_path, monkeypatch):
    stub_gen(tmp_path, monkeypatch, "sleep 30\n")

    async def scenario():
        run = await generation.Generation.start(["prompt"], tmp_path)
        run.cancel()
        await asyncio.wait_for(run.proc.wait(), 5)
        run.cleanup()
        return run

    run = asyncio.run(scenario())
    assert run.cancelled and not run.running
