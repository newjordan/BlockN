"""Bearing, route and damage checks on the compiled Maya temple, built once."""
from collections import defaultdict

import numpy as np
import pytest
from trimesh.creation import box

from core.architecture.palenque_inscripciones import VAULTS, build, route
from core.architecture.quality import _aabb_touch_neighbors
from core.architecture.stone_routes import blocked


@pytest.fixture(scope="module")
def temple():
    return build()


def test_nine_terraces_and_hollow_core(temple):
    blocks = temple.scene.blocks
    assert len(blocks) == len(temple.document.placements) >= 10000
    assert temple.quality.status == "pass", [str(c)[:400] for c in temple.quality.checks if c.status != "pass"]
    bounds = np.array([b.mesh.bounds for b in blocks])
    tiers = np.array([b.parameters.get("tier", -1) for b in blocks])
    widths = [np.ptp(bounds[tiers == i, :, 0]) for i in range(9)]
    np.testing.assert_allclose(widths, np.arange(64, 31, -4))
    # Even the bounding boxes of the sloping stones must not intrude on another member.
    lo, hi = bounds.transpose(1, 0, 2)
    clashes = _aabb_touch_neighbors(lo, hi, -1e-5)
    ids = [b.parameters["primitive_id"] for b in blocks]
    assert not [(ids[i], ids[j]) for i, row in enumerate(clashes) for j in row if i < j][:12]


def seated(frame, spring):
    """Check both stacks in local (span, height, length) axes, including the cap beds."""
    if any(stone is None for stone in frame):
        return False
    for side, stack in ((-1, frame[:8]), (1, frame[8:16])):
        inner = 0 if side > 0 else 1
        if abs(stack[0][0, 1] - spring) > 1e-5:
            return False
        for lower, upper in zip(stack, stack[1:] + [frame[16]]):
            if abs(lower[1, 1] - upper[0, 1]) > 1e-5:
                return False
            overlap = np.minimum(lower[1], upper[1]) - np.maximum(lower[0], upper[0])
            if overlap[2] < 1 or overlap[0] < (.39 if upper is frame[16] else .6):
                return False
            if upper is not frame[16] and abs(side*(lower[inner, 0] - upper[inner, 0]) - .25) > 1e-5:
                return False
    return True


def test_vault_bearings_after_loss_or_slip(temple):
    frames = defaultdict(lambda: [None]*17)
    for block in temple.scene.blocks:
        p = block.parameters
        if p["component_role"] not in ("corbel", "closure"):
            continue
        axis = VAULTS[p["vault"]][0]
        k = 16 if p["component_role"] == "closure" else p["course"] + 8*(p["side"] > 0)
        frame = frames[p["vault"], p["bay"]]
        assert frame[k] is None
        frame[k] = block.mesh.bounds[:, [axis, 1, 2-axis]]
    assert {name: sum(k == name for k, _ in frames) for name in VAULTS} == {
        "turn": 2, "crypt": 7, "portico": 18, "sanctum": 18}
    for (name, _), frame in frames.items():
        spring = VAULTS[name][-1] + 3
        assert seated(frame, spring)
        for i, original in enumerate(frame):
            frame[i] = None
            assert not seated(frame, spring)
            frame[i] = original + [.45, 0, 0]
            assert not seated(frame, spring)
            frame[i] = original


def test_procession_and_tread_damage(temple):
    blocks = temple.scene.blocks
    assert not list(blocked(np.concatenate([b.mesh.triangles for b in blocks]), route()))
    treads = [b.mesh for b in blocks if "tread" in b.parameters and abs(b.parameters.get("lane", 0)+.5) < 3]
    # The last underground stride lands directly on the foundation paving.
    assert len(treads) == 6*72 + 36 + 35
    debris = box(extents=(.24, .25, .24)).triangles
    for tread in treads:
        lo, hi = tread.bounds
        x, _, z = (lo+hi)/2
        sample = [(x, z, hi[1])]
        floor = tread.triangles
        assert not list(blocked(floor, sample))
        assert list(blocked(floor - [0, .25, 0], sample))
        assert list(blocked(np.concatenate([floor, debris + [x, hi[1]+1.7, z]]), sample))
