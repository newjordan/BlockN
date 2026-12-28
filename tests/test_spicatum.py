import json
from dataclasses import replace
from itertools import product
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.spicatum import BORDER, PRODUCT, SIZE, Spicatum, area, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23)
    arch = Spicatum(req)
    lay, unit = arch.layout()
    assert sum(area(poly) for _, poly in arch.bricks(lay, unit)) == pytest.approx(
        (w-2*BORDER)*(d-2*BORDER), abs=1e-7)
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_both_lays_and_missing_brick():
    req = BuildRequest(product=PRODUCT, width=2, depth=2, seed=23,
                       parameters={'brick-lay': 'square'})
    arch = Spicatum(req)
    doc = arch.compose()
    assert doc.fingerprint() == Spicatum(req).compose().fingerprint()
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    assert len({Spicatum(replace(req, seed=i)).layout()[1] for i in range(4)}) > 1
    lay, unit = arch.layout()
    patterns = [list(arch.bricks(mode, unit)) for mode in (lay, 'diagonal')]
    assert patterns[0] != patterns[1]
    for bricks in patterns:
        assert sum(area(poly) for _, poly in bricks) == pytest.approx((2-2*BORDER)**2)
        assert {key[2] for key, _ in bricks} == {0, 1}
    brick = next(p for p in doc.placements if p.role == 'paving_brick')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != brick.id])
    duplicate = replace(doc, placements=[*doc.placements, replace(brick, id='duplicate')])
    for invalid in (damaged, duplicate):
        assert {code for code, ok, *_ in rule_checks(invalid, None) if not ok} == {'complete_herringbone'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'buff-brick-and-tuff', '--param', 'brick-lay=diagonal',
                          '--bundle', str(tmp_path/'pavement'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3, .2, 4), abs=1e-5)
