from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.reticulatum import GAUGES, PRODUCT, SIZE, Reticulatum, rule_checks
from core.architecture.spicatum import area


@pytest.mark.parametrize('w,h,d,gauge', list(product(*SIZE.values(), GAUGES)))
def test_envelope(w, h, d, gauge):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'net-gauge': gauge}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_net_closes_and_grows_without_scaling():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'net-gauge': GAUGES[0]})
    wall = Reticulatum(request)
    pitch, nx, ny = wall.layout()
    fields = list(wall.field(pitch, nx, ny))
    assert sum(area(poly) for _, _, poly in fields) == pytest.approx(4*nx*ny*pitch**2)
    assert min(area(poly) for _, _, poly in fields) >= .4999*pitch**2
    wide = Reticulatum(replace(request, width=6)).layout()
    assert wide[0] == pitch and wide[1] > nx and wide[2] == ny
    assert Reticulatum(replace(request, depth=.82)).layout() == (pitch, nx, ny)
    assert Reticulatum(replace(request, seed=24)).layout()[0] != pitch
    assert Reticulatum(replace(request, parameters={'net-gauge': GAUGES[1]})).layout()[0] > pitch
    points = next(points for key, points in wall.facing(pitch, nx, ny) if key == (-1, 0, 0))
    assert area([(x, y) for x, y, _ in points[4:]]) < area([(x, y) for x, y, _ in points[:4]])


def test_repeat_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'net-gauge': GAUGES[1]})
    doc = Reticulatum(request).compose()
    assert doc.fingerprint() == Reticulatum(request).compose().fingerprint()
    stone = next(p for p in doc.placements if p.role == 'tufello')
    rest = [p for p in doc.placements if p != stone]
    for damaged in (rest, [*doc.placements, stone], [*rest, replace(stone, position=(0, 0, 0))]):
        assert [code for code, ok, *_ in rule_checks(replace(doc, placements=damaged), None)
                if not ok] == ['reticulate_facing']


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'grey-tuff-and-buff-brick', '--param', 'net-gauge=broad-net',
                          '--bundle', str(tmp_path/'wall'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.8, 2.25, .56), abs=1e-5)
