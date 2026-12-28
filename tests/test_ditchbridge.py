from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.ditchbridge import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.historic import roll_request


def limits(p, axis):
    c, d = p.position[axis], p.dimensions[axis]
    return c-d/2, c+d/2


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_bridge_geometry(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'guard-profile': profile}))
    assert result.quality.status == 'pass'
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    doc = result.document
    rules = doc.metadata['ditchbridge_rules']
    half = rules['ditch_span']/2
    planks = sorted(limits(p, 2) for p in doc.placements if p.role == 'plank')
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(planks, planks[1:]))
    for p in doc.placements:
        y0, y1 = limits(p, 1)
        z0, z1 = limits(p, 2)
        if p.role in ('abutment', 'bearing', 'paving'):
            assert z0 >= half-1e-8 or z1 <= -half+1e-8
        if p.role == 'girder':
            assert (z0, z1) == pytest.approx((-half-.28, half+.28))
            assert all(limits(q, 1)[1] == pytest.approx(y0)
                       for q in doc.placements if q.role == 'bearing')
        if p.role in ('paving', 'plank'):
            assert y1 == pytest.approx(rules['deck_height'])
        if p.role in ('post', 'rail'):
            x0, x1 = limits(p, 0)
            assert x0 >= w/2-.20 or x1 <= -w/2+.20
    assert sum(p.role == 'rail' for p in doc.placements) == (
        sum(p.role == 'post' for p in doc.placements)-2)*(1+PROFILES.index(profile))


def test_replay_and_missing_bearing():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.metadata['ditchbridge_rules']['ditch_span'] != build_document(
        replace(req, seed=24)).metadata['ditchbridge_rules']['ditch_span']
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    assert describe_product(PRODUCT)['architect_id'] == 'ditchbridge'
    stone = next(p for p in doc.placements if p.role == 'bearing')
    rest = [p for p in doc.placements if p != stone]
    for placements in (rest, rest+[replace(stone, position=(0, .5, 0))], [*doc.placements, stone]):
        assert not next(rule_checks(replace(doc, placements=placements), None))[1]


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'guard-profile=double-rail',
                          '--bundle', str(tmp_path/'bridge'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'sandstone', 'oak'}
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((3.8, 3.75, 7.2), abs=1e-5)
