from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.riad import PRODUCT, PROFILES, SIZE, Riad, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_arcade_envelope_and_passage(w, h, d, profile):
    model = Riad(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=19,
                              parameters={'arcade-profile': profile}))
    x, z, spring, rise = model.layout()
    doc = model.compose()
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    for axis, span in enumerate((w, h, d)):
        lo = min(p.position[axis]-p.dimensions[axis]/2 for p in doc.placements)
        hi = max(p.position[axis]+p.dimensions[axis]/2 for p in doc.placements)
        assert hi-lo == pytest.approx(span, abs=1e-6)
    arches = [p for p in doc.placements if p.role == 'arch']
    assert {(p.parameters['axis'], p.parameters['side']) for p in arches} == {
        ('x', -1), ('x', 1), ('z', -1), ('z', 1)}
    assert spring > 2.2
    assert max(p.position[1]+p.dimensions[1]/2 for p in arches) > spring + .8*rise
    entry = -x+x/round(2*x/2.55)
    # A continuous line at standing height is clear from the street into the court.
    assert not any(abs(p.position[0]-entry) < p.dimensions[0]/2-1e-6
                   and abs(p.position[1]-1.8) < p.dimensions[1]/2-1e-6
                   and p.position[2]-p.dimensions[2]/2 < -z
                   and p.position[2]+p.dimensions[2]/2 > -d/2
                   for p in doc.placements)


def test_seed_and_damage():
    request = BuildRequest(product=PRODUCT, seed=19)
    doc = Riad(request).compose()
    assert doc.fingerprint() == Riad(request).compose().fingerprint()
    assert Riad(request).layout() != Riad(replace(request, seed=20)).layout()
    arch = next(p for p in doc.placements if p.role == 'arch')
    tile = next(p for p in doc.placements if p.role == 'terrace')
    obstructing = replace(tile, position=(0., tile.position[1], 0.))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {arch.id, tile.id}]
                      + [obstructing])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'riad_arcade', 'riad_open_court'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '19',
                          '--variant', 'marrakesh-green-and-ochre', '--param',
                          'arcade-profile=round-arcade', '--bundle', str(tmp_path/'riad'),
                          '--json-summary'], capture_output=True, text=True, check=True, timeout=30)
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size > 0 for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((12., 5.4, 14.), abs=1e-5)
