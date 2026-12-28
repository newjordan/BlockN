from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.tessellatum import (FRAME, MODULE, PATTERNS, PRODUCT, SIZE,
                                           Tessellatum, rule_checks)


@pytest.mark.parametrize('w,h,d,motif', list(product(*SIZE.values(), PATTERNS)))
def test_envelope(w, h, d, motif):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'motif': motif}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_repeat_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'motif': PATTERNS[0]})
    mosaic = Tessellatum(request)
    gauge, nx, nz = mosaic.layout()
    wider = Tessellatum(replace(request, width=3.5)).layout()
    assert wider[0] == gauge and wider[1] > nx and wider[2] == nz
    assert (wider[1]-nx) % MODULE == 0
    assert Tessellatum(replace(request, seed=24)).layout()[0] != gauge
    alternate = Tessellatum(replace(request, parameters={'motif': PATTERNS[1]}))
    assert list(mosaic.surface()) != list(alternate.surface())
    roles = {(i, j): role for role, i, j, *_ in mosaic.surface()}
    assert all(roles[nx-1-i, j] == roles[i, nz-1-j] == role for (i, j), role in roles.items())
    assert roles[0, 0] == roles[FRAME-1, FRAME-1] == 'dark_tessera'
    assert roles[1, 1] == 'light_tessera'
    doc = mosaic.compose()
    assert doc.fingerprint() == Tessellatum(request).compose().fingerprint()
    tile = next(p for p in doc.placements if p.role == 'dark_tessera')
    rest = [p for p in doc.placements if p != tile]
    failures = lambda pieces: {code for code, ok, *_ in rule_checks(replace(doc, placements=pieces), None) if not ok}
    assert failures(rest) == failures([*doc.placements, tile]) == failures([
        *rest, replace(tile, position=(0, 0, 0))]) == {'tessellatum_fitted_pattern'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'marble-and-red-limestone', '--param', 'motif=four-petal-rosettes',
                          '--bundle', str(tmp_path/'mosaic'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((2.45, .16, 3.05), abs=1e-5)
