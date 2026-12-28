from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cetaria import Cetaria, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,rhythm', list(product(*SIZE.values(), ('compact', 'broad'))))
def test_envelope(w, h, d, rhythm):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'vat-rhythm': rhythm}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grid_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'vat-rhythm': 'compact'})
    architect = Cetaria(request)
    for axis, name in enumerate(('width', 'depth')):
        low, high = SIZE[name]
        assert Cetaria(replace(request, **{name: high})).layout()[axis] > Cetaria(
            replace(request, **{name: low})).layout()[axis]
    assert len({Cetaria(replace(request, seed=i, width=5.15)).layout() for i in range(20)}) > 1
    document = architect.compose()
    assert document.fingerprint() == Cetaria(request).compose().fingerprint()
    cove = next(p for p in document.placements if p.role == 'cove')
    slab = next(p for p in document.placements if p.role == 'lining_floor')
    x, _, z = slab.position
    plug = replace(slab, id='plug', role='masonry', position=(x, .6, z), dimensions=(.2, .2, .2))
    for placements, code in (([p for p in document.placements if p != cove], 'vat_lining'),
                             ([*document.placements, plug], 'vat_open_wells')):
        broken = replace(document, placements=placements)
        assert {name for name, ok, *_ in rule_checks(broken, None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'tuff-and-pale-mortar', '--param', 'vat-rhythm=broad',
                          '--bundle', str(tmp_path/'vats'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.6, 1.4, 8.4), abs=1e-5)
