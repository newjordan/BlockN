from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.archivolt import Archivolt, FLOOR, PRODUCT, PROFILES, SIZE, SPRING, STEP, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('width,height,depth,profile', list(product(*SIZE.values(), PROFILES)))
def test_portal_envelope_and_recesses(width, height, depth, profile):
    req = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth, seed=23,
                       parameters={'arch-orders': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    orders, half, _ = Archivolt(req).layout()
    stones = [p for p in result.document.placements if p.role == 'voussoir']
    assert {p.parameters['order'] for p in stones} == set(range(2 if profile == PROFILES[0] else 3))
    for p in stones:
        assert p.position[2] - p.dimensions[2]/2 == pytest.approx(-depth/2+(orders-1-p.parameters['order'])*STEP)
    # The rectangular part of the door must be clear all the way through.
    for p in result.document.placements:
        x, y, _ = p.position
        w, h, _ = p.dimensions
        assert abs(x)-w/2 >= half-1e-6 or y+h/2 <= FLOOR+1e-6 or y-h/2 >= SPRING-1e-6


def test_repeatable_members_and_growth():
    req = roll_request(PRODUCT, 23)
    assert req == roll_request(PRODUCT, 23)
    doc = Archivolt(req).compose()
    assert doc.fingerprint() == Archivolt(req).compose().fingerprint()
    assert Archivolt(req).layout()[1] != Archivolt(replace(req, seed=31)).layout()[1]
    low = Archivolt(replace(req, height=3.8)).compose()
    high = Archivolt(replace(req, height=6.0)).compose()
    assert len(high.placements) > len(low.placements)
    assert [p for p in high.placements if p.role == 'voussoir'] == [p for p in low.placements if p.role == 'voussoir']
    idx = next(i for i, p in enumerate(doc.placements) if p.role == 'voussoir')
    assert not next(rule_checks(replace(doc, placements=doc.placements[:idx]+doc.placements[idx+1:]), None))[1]


def test_export_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'red-sandstone', '--param', 'arch-orders=three-orders',
                          '--bundle', str(tmp_path/'portal'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    artifacts = summary['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in artifacts.values())
    scene = trimesh.load_scene(artifacts['glb'])
    assert np.allclose(scene.extents, (4.8, 4.3, 1.8), atol=1e-5, rtol=0)
