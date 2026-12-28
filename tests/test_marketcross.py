from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.marketcross import MarketCross, PRODUCT, PROFILES, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'roof-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'roof-profile': 'bell-cast'})
    doc = MarketCross(request).compose()
    assert doc.fingerprint() == MarketCross(request).compose().fingerprint()
    assert describe_product(PRODUCT)['architect_id'] == 'marketcross'
    assert MarketCross(replace(request, seed=24)).layout()[-1] != MarketCross(request).layout()[-1]
    bigger = MarketCross(replace(request, width=8, depth=8)).compose()
    assert sum(p.role == 'tile' for p in bigger.placements) > sum(p.role == 'tile' for p in doc.placements)
    assert sum(p.role == 'post' for p in bigger.placements) == 8
    plug = replace(next(p for p in doc.placements if p.role == 'post'), id='plug', position=(0, 1, 0),
                   role='obstruction')
    for parts, code in (([p for p in doc.placements if not (p.role == 'brace' and p.parameters['bay'] == 0)],
                         'oak_arcade'),
                        ([p for p in doc.placements if not (p.role == 'tile' and p.parameters['facet'] == 0)],
                         'polygonal_roof'),
                        ([*doc.placements, plug], 'open_bays')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=parts), None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-clay', '--param', 'roof-profile=bell-cast',
                          '--bundle', str(tmp_path/'cross'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((6, 5.6, 6), abs=1e-5)
