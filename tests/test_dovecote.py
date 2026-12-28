from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.dovecote import Dovecote, FLOOR, PRODUCT, RHYTHMS, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,rhythm', list(product(*SIZE.values(), RHYTHMS)))
def test_envelope(w, h, d, rhythm):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'nest-rhythm': rhythm}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_nesting_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'nest-rhythm': 'staggered'})
    model = Dovecote(request)
    doc = model.compose()
    assert doc.fingerprint() == Dovecote(request).compose().fingerprint()
    assert Dovecote(replace(request, seed=24)).layout()[2] != model.layout()[2]
    assert describe_product(PRODUCT)['architect_id'] == 'dovecote'
    assert roll_request(PRODUCT, 12) == roll_request(PRODUCT, 12)
    (_, _, even), (_, _, odd), *_ = list(model.nesting())
    assert len(odd) == len(even)+1
    assert odd[0][1] == pytest.approx(sum(even[0])/2)
    for field, role, size in [('width', 'tile', 6), ('height', 'shelf', 8), ('depth', 'rafter', 7)]:
        expanded = Dovecote(replace(request, **{field: size})).compose()
        assert sum(p.role == role for p in expanded.placements) > sum(p.role == role for p in doc.placements)
    shelf = next(p for p in doc.placements if p.role == 'shelf')
    z = model.layout()[1]
    plug = replace(shelf, id='plug', role='shell', position=(0, FLOOR+.5, -z+.15), dimensions=(.2, .2, .2))
    for parts, expected in (([p for p in doc.placements if p.id != shelf.id], 'dovecote_lining'),
                            ([*doc.placements, plug], 'dovecote_access')):
        assert {code for code, ok, *_ in rule_checks(replace(doc, placements=parts), None) if not ok} == {expected}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-slate', '--param', 'nest-rhythm=staggered',
                          '--bundle', str(tmp_path/'dovecote'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4.8, 6.2, 5), abs=1e-5)
