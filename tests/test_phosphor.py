"""Unit tests for BlockN's official pure-Python P1 green phosphor wireframe renderer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from core.architecture.phosphor import (
    PHOSPHOR,
    VIEWPORT_BG,
    load_geometry,
    render_phosphor_plate,
    render_phosphor_sheet,
    render_phosphor_view,
)


def _sample_tower() -> list[tuple[str, trimesh.Trimesh]]:
    base = trimesh.creation.box(extents=(8.0, 4.0, 8.0))
    base.apply_translation((0.0, 2.0, 0.0))
    shaft = trimesh.creation.box(extents=(5.0, 10.0, 5.0))
    shaft.apply_translation((0.0, 9.0, 0.0))
    spire = trimesh.creation.cone(radius=3.2, height=6.0, sections=8)
    spire.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0]))
    spire.apply_translation((0.0, 14.0, 0.0))
    return [("plinth", base), ("shaft", shaft), ("spire", spire)]


def test_phosphor_view_is_black_canvas_with_green_wireframe():
    model = load_geometry(_sample_tower())
    assert model.member_count == 3
    assert len(model.feature_edges) > 20

    img = render_phosphor_view(model, 480, 320, show_grid=True, show_axes=True, bloom=True)
    arr = np.asarray(img)
    assert arr.shape == (320, 480, 3)
    # Corner background is pure #000000 black (never beige/cream!)
    assert tuple(arr[0, 0]) == VIEWPORT_BG
    assert tuple(arr[0, -1]) == VIEWPORT_BG
    # Bright P1 phosphor green pixels present and red/blue channels stay dark relative to green
    bright_green = (arr[:, :, 1] >= 180) & (arr[:, :, 0] < 90) & (arr[:, :, 2] < 120)
    assert int(bright_green.sum()) > 500
    # Zero warm beige/cream pixels (high R + high G + high B)
    beige = (arr[:, :, 0] > 200) & (arr[:, :, 1] > 190) & (arr[:, :, 2] > 160)
    assert int(beige.sum()) == 0


def test_phosphor_growth_frontier_and_section_cut():
    model = load_geometry(_sample_tower())
    grow = render_phosphor_view(model, 360, 240, progress=0.55, show_grid=True, show_axes=False)
    arr = np.asarray(grow)
    # Hot white-green placement frontier appears during partial growth
    hot = (arr[:, :, 1] >= 220) & (arr[:, :, 0] >= 140)
    assert int(hot.sum()) > 20

    cut = render_phosphor_view(model, 360, 240, clip_axis="z", clip_at=0.0, clip_keep="ge")
    assert np.asarray(cut)[:, :, 1].max() >= 200


def test_phosphor_plate_and_sheet_outputs(tmp_path: Path):
    tower = _sample_tower()
    plate_path = render_phosphor_plate(
        tower,
        "TEST TOWER",
        "unit test phosphor plate",
        tmp_path / "plate.png",
        size=(800, 560),
    )
    assert plate_path.is_file()
    plate = Image.open(plate_path)
    assert plate.size == (800, 560)
    arr = np.asarray(plate)
    assert tuple(arr[0, 0]) == VIEWPORT_BG
    assert int((arr[:, :, 1] >= PHOSPHOR[1] - 20).sum()) > 1000

    sheet_path = render_phosphor_sheet(
        [("tower_a", tower), ("tower_b", tower)],
        tmp_path / "sheet.png",
        columns=2,
        cell=(320, 220),
        title="BLOCKN // TEST SHEET",
    )
    assert sheet_path.is_file()
    assert Image.open(sheet_path).size[0] > 600
