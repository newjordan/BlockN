from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cloaca import Cloaca, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_drain_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_bond_and_clearance():
    req = BuildRequest(product=PRODUCT, seed=23)
    arch = Cloaca(req)
    _, _, wedges, spans = arch.layout()
    assert Cloaca(replace(req, depth=16)).layout()[3] > spans
    assert len({Cloaca(replace(req, seed=i)).layout()[3] for i in range(16)}) > 1
    doc = arch.compose()
    assert doc.fingerprint() == Cloaca(req).compose().fingerprint()
    stones = [p for p in doc.placements if p.role == 'voussoir']
    pitch = arch.d/spans
    for lane, steps in ((0, range(1, spans)), (1, (i+.5 for i in range(spans)))):
        actual = sorted(p.position[2]+p.dimensions[2]/2 for p in stones if p.parameters['lane'] == lane)
        assert actual[:-1] == pytest.approx([-arch.d/2+k*pitch for k in steps])
    assert {p.parameters['lane'] for p in stones if p.parameters['keystone']} == {wedges//2}
    stone = stones[0]
    plug = replace(stone, id='plug', role='abutment', block_type='CUBE', parameters={},
                   position=(0, .5, 0), dimensions=(.5, .5, .5))
    for placements, code in (([p for p in doc.placements if p != stone], 'complete_barrel_bond'),
                             ([*doc.placements, plug], 'clear_drain_bore')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok} == {code}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'limestone-and-brick', '--bundle', str(tmp_path/'drain'),
                          '--json-summary'], capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((2.6, 3, 8), abs=1e-5)
