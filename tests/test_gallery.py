"""Gallery rows, captions and folder rules."""

import os

from mflux_tui import gallery


def test_lora_summary():
    assert gallery.lora_summary({}) == ""
    assert gallery.lora_summary({"lora_paths": ["/a/x.safetensors"]}) == "x ×1.0"
    assert gallery.lora_summary({"lora_paths": ["/a/x.safetensors", "y.safetensors"],
                             "lora_scales": [0.5, 2]}) == "x ×0.5, y ×2"


def test_display_path_and_inside_output(tmp_path, monkeypatch):
    monkeypatch.setattr(gallery, "OUTPUT", tmp_path)
    assert gallery.display_path(tmp_path) == "/"
    assert gallery.display_path(tmp_path / "trips" / "2026") == "/trips/2026"
    assert gallery.inside_output(tmp_path / "a.png")
    assert not gallery.inside_output(tmp_path / ".." / "x.png")
    assert not gallery.inside_output(tmp_path.parent)


def test_gallery_items_order_and_captions(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(gallery, "OUTPUT", tmp_path)
    (tmp_path / "b").mkdir()
    (tmp_path / "A").mkdir()
    (tmp_path / ".hidden").mkdir()
    for name, age in (("old.png", 100), ("new.png", 200)):
        Image.new("RGB", (2, 2)).save(tmp_path / name)
        os.utime(tmp_path / name, (age, age))
    items = gallery.gallery_items(tmp_path)
    assert [(i.kind, i.path.name) for i in items] == [
        ("folder", "A"), ("folder", "b"), ("image", "new.png"), ("image", "old.png")]
    assert gallery.gallery_items(tmp_path / "b")[0].kind == "up"
    assert "0 images, 0 folders" in items[0].caption
    assert "File    new.png" in items[2].caption.plain


def test_move_targets_excludes_current_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(gallery, "OUTPUT", tmp_path)
    (tmp_path / "trips").mkdir()
    image = tmp_path / "trips" / "a.png"
    assert gallery.move_targets(image) == [tmp_path]
    assert gallery.move_targets(tmp_path / "a.png") == [tmp_path / "trips"]


def test_image_details_shows_a_seed_of_zero():
    assert "Seed    0" in gallery.image_details({"seed": 0, "prompt": "p"}, "a.png").plain


def test_image_details_omits_missing_settings():
    plain = gallery.image_details({"prompt": "p"}, "a.png").plain
    assert "Seed" not in plain and "Size" not in plain and "File    a.png" in plain


def test_move_targets_work_when_output_sits_under_a_dot_directory(tmp_path, monkeypatch):
    output = tmp_path / ".projects" / "output"
    (output / "trips").mkdir(parents=True)
    monkeypatch.setattr(gallery, "OUTPUT", output)
    assert gallery.move_targets(output / "a.png") == [output / "trips"]


def test_move_targets_skip_hidden_subfolders(tmp_path, monkeypatch):
    (tmp_path / ".steps").mkdir()
    monkeypatch.setattr(gallery, "OUTPUT", tmp_path)
    assert gallery.move_targets(tmp_path / "trips" / "a.png") == [tmp_path]
