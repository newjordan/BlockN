from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildDocument, BuildRequest, build, describe_product
from core.architecture.aqueduct import Aqueduct, GRADE, LIGHT, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'channel-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar_and_channel_grade():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'channel-profile': 'open-section'})
    arch = Aqueduct(req)
    doc = arch.compose()
    assert doc.fingerprint() == Aqueduct(req).compose().fingerprint()
    assert describe_product(PRODUCT)['architect_id'] == 'aqueduct'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    short, tall, long, wide = [Aqueduct(replace(req, **kw)).compose() for kw in
                              ({'depth': 12}, {'height': 12}, {'depth': 36}, {'width': 3.6})]
    assert short.metadata['aqueduct_rules']['bays'] < long.metadata['aqueduct_rules']['bays']
    assert sum(p.role == 'pier' for p in tall.placements) > sum(p.role == 'pier' for p in doc.placements)
    for reach in (short, long, wide):
        bed = [p for p in reach.placements if p.role == 'lining' and p.dimensions[0] > .8]
        assert all(p.dimensions[0] == pytest.approx(LIGHT) for p in bed)
        upstream, downstream = min(bed, key=lambda p: p.position[2]), max(bed, key=lambda p: p.position[2])
        assert upstream.position[1]-downstream.position[1] == pytest.approx(
            GRADE*(downstream.position[2]-upstream.position[2]))
    assert all(ok for _, ok, *_ in rule_checks(BuildDocument.from_dict(doc.to_dict()), None))


def test_missing_stones_and_obstructed_passages():
    arch = Aqueduct(BuildRequest(product=PRODUCT, seed=23))
    doc = arch.compose()
    stone = next(p for p in doc.placements if p.role == 'ring')
    _, _, base, spring, _, centers, _ = arch.layout()

    def failures(placements):
        return {code for code, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok}

    assert failures([p for p in doc.placements if p.id != stone.id]) == {'aqueduct_fitted_members'}
    shifted = replace(stone, position=(stone.position[0]+.15, *stone.position[1:]))
    assert failures([shifted if p.id == stone.id else p for p in doc.placements]) == {'aqueduct_fitted_members'}
    for y, z in ((spring/2, centers[0]), (base+.6, 0)):
        plug = replace(stone, id='plug', role='obstruction', dimensions=(.1, .1, .1), position=(0, y, z))
        assert failures([*doc.placements, plug]) == {'aqueduct_clear_passages'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'tuff-and-pale-lining', '--param', 'channel-profile=covered-specus',
                          '--bundle', str(tmp_path/'aqueduct'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((2.6, 8, 21), abs=1e-5)
