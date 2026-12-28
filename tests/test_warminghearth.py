from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.warminghearth import WarmingHearth, PRODUCT, PROFILES, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'hood-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23)
    hall = WarmingHearth(req)
    doc = hall.compose()
    assert doc.fingerprint() == WarmingHearth(req).compose().fingerprint()
    assert hall.layout()[0] != WarmingHearth(replace(req, seed=24)).layout()[0]
    base = WarmingHearth(replace(req, parameters={'hood-profile': PROFILES[0]}))
    tall = WarmingHearth(replace(req, parameters={'hood-profile': PROFILES[1]}))
    assert tall.layout()[1] > base.layout()[1]
    assert describe_product(PRODUCT)['architect_id'] == 'warminghearth'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    for role in ('lintel', 'hood', 'stack'):
        member = next(p for p in doc.placements if p.role == role)
        missing = replace(doc, placements=[p for p in doc.placements if p.id != member.id])
        assert {c for c, ok, *_ in rule_checks(missing, None) if not ok} == {'warminghearth_smoke_enclosure'}
    for position in ((0, 1, 0), (0, 3.5, .8)):
        plug = replace(member, id='plug', role='obstruction', position=position)
        blocked = replace(doc, placements=[*doc.placements, plug])
        assert {c for c, ok, *_ in rule_checks(blocked, None) if not ok} == {'warminghearth_open_passages'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-buff-brick', '--param', 'hood-profile=tall-hood',
                          '--bundle', str(tmp_path/'warminghearth'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4.4, 4.6, 3), abs=1e-5)
