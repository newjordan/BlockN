from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.sedilia import PRODUCT, SIZE, Sedilia, rule_checks


@pytest.mark.parametrize('w,h,d,order', list(product(*SIZE.values(), ('high-left', 'high-right'))))
def test_envelope(w, h, d, order):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'seat-order': order}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_layout_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'seat-order': 'high-left'})
    model = Sedilia(request)
    document = model.compose()
    assert document.fingerprint() == Sedilia(request).compose().fingerprint()
    assert model.layout()[0] != Sedilia(replace(request, seed=24)).layout()[0]
    assert [y for _, y in model.layout()[-1]] == [.60, .51, .42]
    opposite = Sedilia(replace(request, parameters={'seat-order': 'high-right'}))
    assert [y for _, y in opposite.layout()[-1]] == [.42, .51, .60]
    assert Sedilia(replace(request, height=3.8)).layout()[-1] == model.layout()[-1]
    for role, code in (('seat', 'sedilia_seat_fit'), ('voussoir', 'sedilia_arch_rings')):
        member = next(p for p in document.placements if p.role == role)
        broken = replace(document, placements=[p for p in document.placements if p != member])
        assert {name for name, ok, *_ in rule_checks(broken, None) if not ok} == {code}
    stone = next(p for p in document.placements if p.role == 'pier')
    plug = replace(stone, id='plug', position=(0, 1, 0), dimensions=(.15, .15, .15))
    blocked = replace(document, placements=[*document.placements, plug])
    assert {name for name, ok, *_ in rule_checks(blocked, None) if not ok} == {'sedilia_clear_recesses'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'red-sandstone', '--param', 'seat-order=high-right',
                          '--bundle', str(tmp_path/'sedilia'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.6, 3, .95), abs=1e-5)
