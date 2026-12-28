from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.gallarija import Gallarija, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_balcony_envelope(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=19,
                           parameters={'balcony-lights': profile})
    projection,bays,levels,lights = Gallarija(request).layout()
    doc = Gallarija(request).compose()
    placements = doc.placements
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    for axis, size in enumerate((w,h,d)):
        low = min(p.position[axis]-p.dimensions[axis]/2 for p in placements)
        high = max(p.position[axis]+p.dimensions[axis]/2 for p in placements)
        assert high-low == pytest.approx(size, abs=1e-5)
    count = bays*(levels-1)
    assert sum(p.role == 'corbel' for p in placements) == count*2
    assert sum(p.role == 'glazing' and 'light' in p.parameters for p in placements) == count*lights
    assert min(p.position[1]-p.dimensions[1]/2 for p in placements if p.role == 'corbel') > 2.1
    # Both aligned ground entrances stay open through the full masonry thickness.
    entry = -w/2+w/(2*bays)
    for z in (-d/2+projection+.16, d/2-.16):
        assert not any(all(abs(a-b) < size/2-1e-6 for a,b,size in zip(
            (entry,1.2,z), p.position, p.dimensions)) for p in placements)


def test_seed_and_member_damage():
    request = roll_request(PRODUCT, 13)
    doc = Gallarija(request).compose()
    assert doc.fingerprint() == Gallarija(request).compose().fingerprint()
    assert Gallarija(request).layout()[0] != Gallarija(replace(request, seed=14)).layout()[0]
    corbel = next(p for p in doc.placements if p.role == 'corbel')
    light = next(p for p in doc.placements if p.role == 'glazing' and 'light' in p.parameters)
    shifted = replace(light, position=(light.position[0]+.12,*light.position[1:]))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != corbel.id and p.id != light.id]+[shifted])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'supported_balconies', 'complete_balcony_lights'}


def test_cli_export(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '19',
                          '--variant', 'pale-limestone-and-blue', '--param', 'balcony-lights=five-lights',
                          '--bundle', str(tmp_path/'house'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    artifacts = summary['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((7.2,9.8,9.), abs=1e-5)
