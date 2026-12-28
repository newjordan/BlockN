from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.tholos import BASE_RADIUS, ENTRY_HALF, ORDERS, PRODUCT, SIZE, Tholos, rule_checks


@pytest.mark.parametrize('w,h,d,order', list(product(*SIZE.values(), ORDERS)))
def test_envelope(w, h, d, order):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'column-order': order}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'column-order': ORDERS[1]})
    model = Tholos(request)
    doc = model.compose()
    assert doc.fingerprint() == Tholos(request).compose().fingerprint()
    assert model.layout()[3] != Tholos(replace(request, seed=24)).layout()[3]
    assert describe_product(PRODUCT)['architect_id'] == 'tholos'
    reroll = roll_request(PRODUCT, 35)
    assert reroll == roll_request(PRODUCT, 35)
    assert Tholos(reroll).compose().placements

    small = Tholos(replace(request, width=8., depth=8.))
    wide = Tholos(replace(request, width=13., depth=8.))
    large = Tholos(replace(request, width=13., depth=13.))
    assert small.layout() == wide.layout()  # extra width belongs to the forecourt
    assert large.layout()[2] > small.layout()[2]
    bases = [p for p in small.compose().placements if p.role == 'base' and p.position[2] < 0]
    assert min(abs(p.position[0]) for p in bases)-BASE_RADIUS >= ENTRY_HALF

    drum = next(p for p in doc.placements if p.role == 'shaft')
    plug = replace(drum, id='plug', role='obstruction', position=(0, 1.3, -model.layout()[2]))
    for parts, code in (([p for p in doc.placements if p.id != drum.id], 'round_order'),
                        ([p for p in doc.placements if not (p.role == 'tile' and p.parameters['bay'] == 0)],
                         'round_roof'),
                        ([*doc.placements, plug], 'walk_and_door')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=parts), None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'marble-and-clay', '--param', 'column-order=sixteen-columns',
                          '--bundle', str(tmp_path/'round-temple'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((10, 6.5, 11), abs=1e-5)
