from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.pistrinum import PATTERNS, PAVING, Pistrinum, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PATTERNS)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'mill-layout': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_stations_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'mill-layout': 'paired-rows'})
    court = Pistrinum(request)
    assert len(Pistrinum(replace(request, depth=17)).layout()) > len(court.layout())
    assert Pistrinum(replace(request, seed=24)).layout() != court.layout()
    assert len(court.layout()) == 2*len(Pistrinum(replace(
        request, parameters={'mill-layout': 'axial-row'})).layout())
    for role, _, _, mesh in court.stations():
        assert mesh.is_volume
        if role == 'catillus':
            low, high = mesh.bounds
            x, _, z = (low+high)/2
            assert min(((vx-x)**2+(vz-z)**2)**.5 for vx, _, vz in mesh.vertices) > .05
    document = court.compose()
    assert document.fingerprint() == Pistrinum(request).compose().fingerprint()
    stone = next(p for p in document.placements if p.role == 'catillus')
    missing = replace(document, placements=[p for p in document.placements if p != stone])
    assert {code for code, ok, *_ in rule_checks(missing, None) if not ok} == {
        'pistrinum_complete_stations'}
    flag = next(p for p in document.placements if p.role == 'paving')
    plug = replace(flag, id='plug', position=(0, PAVING+.1, 0), dimensions=(.2, .2, .2))
    blocked = replace(document, placements=[*document.placements, plug])
    assert {code for code, ok, *_ in rule_checks(blocked, None) if not ok} == {
        'pistrinum_clear_aisle'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'terracotta-pavers', '--param', 'mill-layout=paired-rows',
                          '--bundle', str(tmp_path/'mill-court'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((7, 1.45, 10), abs=1e-5)
