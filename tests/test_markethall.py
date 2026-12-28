from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.markethall import BRACES, PRODUCT, SIZE, MarketHall, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), BRACES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'brace-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_frame_grammar():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'brace-profile': 'straight-knees'})
    model = MarketHall(request)
    doc = model.compose()
    assert doc.fingerprint() == MarketHall(request).compose().fingerprint()
    assert describe_product(PRODUCT)['architect_id'] == 'markethall'
    assert len(MarketHall(replace(request, depth=12)).layout()[1]) > len(model.layout()[1])
    assert MarketHall(replace(request, seed=24)).layout()[2] != model.layout()[2]
    assert {p.parameters['roof_face'] for p in doc.placements if p.role == 'tile'} == set(range(4))
    brace = next(p for p in doc.placements if p.role == 'brace')
    bowed = MarketHall(replace(request, parameters={'brace-profile': 'bowed-knees'})).compose()
    other = next(p for p in bowed.placements if p.role == 'brace')
    assert other.id == brace.id and other != brace
    plug = replace(next(p for p in doc.placements if p.role == 'post'), id='plug', position=(0, 1, 0))
    for parts, code in (([p for p in doc.placements if p != brace], 'braced_bays'),
                        ([*doc.placements, plug], 'open_arcade')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=parts), None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-slate', '--param', 'brace-profile=bowed-knees',
                          '--bundle', str(tmp_path/'hall'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.4, 5.4, 9), abs=1e-5)
