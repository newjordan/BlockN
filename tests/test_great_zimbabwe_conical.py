"""Survey the world-space meshes directly; the plate builder also audits the compiled GLB."""
from collections import Counter
from math import dist

import numpy as np
import pytest

from core.architecture.great_zimbabwe_conical import (
    BED, GRADE, LANE, PASSAGE, TOWERS, Masonry, plan, route, soundings,
)
from core.architecture.stone_routes import blocked


@pytest.fixture(scope="module")
def stones():
    rows = []

    def receive(role, mesh, **tags):
        rows.append((role, mesh.triangles, tags))

    Masonry(receive).assemble()
    return rows


@pytest.fixture(scope="module")
def tri(stones):
    return np.concatenate([t for _, t, _ in stones])


def test_positive_volumes_and_chevron_beds(stones, tri):
    assert 20_000 < len(stones) < 25_000
    assert np.isfinite(tri).all()
    a, b, c = tri.transpose(1, 0, 2)
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    starts = np.cumsum([0]+[len(t) for _, t, _ in stones[:-1]])
    assert np.min(np.add.reduceat(volume, starts)) > .001
    bands = [(t, p) for role, t, p in stones if role == "chevron"]
    assert Counter(p["course"] for _, p in bands) == {26: 100, 28: 100}
    for t, p in bands:
        ends = [plan(i, 1.54) for i in (p["station"], p["station"]+1)]
        # Both ends of a slant stone have the same gauge, but not the same bed level.
        vertices = t.reshape(-1, 3)
        levels = [vertices[np.linalg.norm(vertices[:, [0, 2]]-end, axis=1) < 1e-6, 1] for end in ends]
        assert all(abs(np.ptp(h)-.22) < 1e-6 for h in levels)
        assert levels[1].min()-levels[0].min() == pytest.approx(.35*(-1)**p["station"])


def sealed(triangles, center, height):
    """Cancel matching internal triangles. Only end disks and the sloping skin may remain."""
    faces = np.round(triangles, 6)
    counts = Counter(tuple(sorted(map(tuple, f))) for f in faces)
    if max(counts.values()) > 2:
        return False
    exposed = np.array([k for k, n in counts.items() if n == 1])
    y = exposed[:, :, 1] - GRADE
    r = np.linalg.norm(exposed[:, :, [0, 2]] - center, axis=2)
    envelope = 2.8*(1 - .33*y/height - .33*(y/height)**2)
    return np.all((np.abs(y) < 1e-5).all(1) | (np.abs(y-height) < 1e-5).all(1)
                  | (np.abs(r-envelope) < 1e-5).all(1))


def test_solid_cone_lost_kernel_and_slipped_ring(stones):
    tower = [(t, p) for _, t, p in stones if p.get("tower") == 143]
    assert Counter(p["course"] for _, p in tower) == dict.fromkeys(range(35), 25)
    whole = np.concatenate([t for t, _ in tower])
    center = plan(*TOWERS[0][:2])
    assert sealed(whole, center, 10.5)
    hollow = [t for role, t, p in stones
              if p.get("tower") == 143 and not (role == "kernel" and p["course"] == 13)]
    assert not sealed(np.concatenate(hollow), center, 10.5)
    slipped = [t+[.025, 0, 0] if p["course"] == 11 else t for t, p in tower]
    assert not sealed(np.concatenate(slipped), center, 10.5)


def full_section(hits, course):
    outer, inner = hits[hits < 5.5], hits[hits > 5.5]
    count = {4: 4, 10: 4, 31: 2}.get(course, 3)
    if len(outer) != count*2 or len(inner) != (4 if course < 21 else 0):
        return False
    for row in (outer, inner):
        if not np.allclose(row[1:-1:2], row[2::2], atol=1e-6):
            return False
    level = course+.37
    return (abs(outer[0]-.032*level) < (.09 if 26 <= course < 30 else .004)
            and abs(outer[-1]-(4.8-.032*level)) < .004
            and (not len(inner) or abs(inner[0]-outer[-1]-(1.52+.047*level)) < .004))


def test_wall_batter_bond_and_local_damage(stones, tri):
    for station in (73.41, 93.41, 122.41):
        levels = GRADE + BED*(np.arange(32)+.37)
        for j, hits in enumerate(soundings(tri, station, levels)):
            assert full_section(hits, j), (station, j, hits)
    for role, j in (("packing", 3), ("tie", 4), ("lining", 5), ("parallel", 6), ("chevron", 26)):
        level = GRADE+BED*(j+.37)
        row = [(kind, t) for kind, t, p in stones
               if p.get("course") == j and 88 <= p.get("station", -1) <= 95]

        def intact(parts):
            return full_section(next(soundings(np.concatenate(parts), 93.91, [level])), j)

        assert intact([t for _, t in row])
        assert not intact([t for kind, t in row if kind != role])
        assert not intact([t+[.16, 0, 0] if kind == role else t for kind, t in row])


def test_gate_to_tower_passage_and_obstruction(stones, tri):
    assert sum(dist(plan(i, LANE), plan(i+1, LANE)) for i in range(*PASSAGE)) == pytest.approx(55, abs=.1)
    assert not list(blocked(tri, route()))
    # Move one actual inner leaf stone into the aisle without disturbing the paving.
    fall = next(t for role, t, p in stones if role == "parallel" and p["course"] == 2 and p["station"] == 72)
    x, z = plan(73, LANE)
    shift = [x, GRADE+.5, z] - fall.mean(axis=(0, 1))
    assert list(blocked(np.concatenate([tri, fall+shift]), [(x, z, GRADE)]))
    intact = [t for role, t, _ in stones if role != "step"]
    x, z = plan(0, 2.0)
    assert list(blocked(np.concatenate(intact), [(x, z, GRADE+.48)]))
