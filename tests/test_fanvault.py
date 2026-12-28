from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.fanvault import FanVault, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('width,height,depth,profile', list(product(*SIZE.values(), PROFILES)))
def test_fans_fit_the_envelope(width, height, depth, profile):
    req = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                       seed=23, parameters={'fan-pattern': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    _, stations, _, _, _, ribs = FanVault(req).layout()
    members = result.document.placements
    assert {p.parameters['rib'] for p in members if p.role == 'rib'} == set(range(ribs))
    for bay in range(len(stations)-1):
        crown = [p for p in members if p.role == 'crown' and p.parameters['bay'] == bay]
        assert {(p.parameters['side'], p.parameters['end']) for p in crown} == set(product((-1, 1), range(2)))
        assert all(p.position[1]+p.dimensions[1]/2 == pytest.approx(height) for p in crown)


def test_repeatable_bays_and_missing_rib():
    req = roll_request(PRODUCT, 23)
    doc = FanVault(req).compose()
    assert req == roll_request(PRODUCT, 23)
    assert doc.fingerprint() == FanVault(req).compose().fingerprint()
    short, long = (FanVault(replace(req, depth=d)).layout()[1] for d in SIZE['depth'])
    assert len(long) > len(short)
    i = next(i for i, p in enumerate(doc.placements) if p.role == 'rib')
    assert not next(rule_checks(replace(doc, placements=doc.placements[:i]+doc.placements[i+1:]), None))[1]


def test_export_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'honey-sandstone', '--param', 'fan-pattern=ten-ribs',
                          '--bundle', str(tmp_path/'fan'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    artifacts = summary['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((6, 7, 12), abs=1e-5)
