from dataclasses import replace
from itertools import product
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.battlement import Battlement, PARAPET_DEPTH, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_dimensions_and_reveals(w, h, d, profile):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       parameters={'loop-profile': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    merlons, slit, reveal = Battlement(req).layout()
    jambs = [p for p in result.document.placements if p.role == 'jamb']
    for i, (a, b) in enumerate(merlons):
        center = (a+b)/2
        for side in (-1, 1):
            vertices = np.concatenate([
                np.array(p.parameters['vertices'])*p.dimensions+p.position
                for p in jambs if p.parameters['bay'] == i and p.parameters['side'] == side
            ])
            for z, half in ((-d/2, slit), (-d/2+PARAPET_DEPTH, reveal)):
                section = vertices[np.isclose(vertices[:, 2], z)]
                assert min(side*(section[:, 0]-center)) == pytest.approx(half, abs=1e-5)
        if i:
            assert a-merlons[i-1][1] > .5


def test_replay_and_members():
    req = roll_request(PRODUCT, 23)
    doc = Battlement(req).compose()
    assert roll_request(PRODUCT, 23) == req
    assert Battlement(req).compose().fingerprint() == doc.fingerprint()
    assert Battlement(replace(req, seed=31)).compose().fingerprint() != doc.fingerprint()
    assert len(Battlement(replace(req, width=15)).layout()[0]) > len(Battlement(replace(req, width=3.6)).layout()[0])
    cap = next(p for p in doc.placements if p.role == 'coping')
    for placements in ([p for p in doc.placements if p != cap], [*doc.placements, cap]):
        assert not next(rule_checks(replace(doc, placements=placements), None))[1]


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'red-sandstone', '--param', 'loop-profile=wide-reveal',
                          '--bundle', str(tmp_path/'battlement'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    artifacts = summary['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((7.2, 3.6, 1.9), abs=1e-5)
