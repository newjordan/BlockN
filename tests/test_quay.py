from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, describe_product
from core.architecture.quay import (
    GOING, LOW, PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks,
)


def bounds(p):
    return tuple((c-s/2, c+s/2) for c, s in zip(p.position, p.dimensions))


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_quay_geometry(w, h, d, profile):
    order = PROFILES.index(profile)
    doc = build_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                      variant=VARIANTS[order], seed=23,
                                      parameters={'landing-profile': profile}))
    rules = doc.metadata['quay_rules']
    foot, head = rules['stair_foot'], rules['stair_head']
    half = rules['stair_width']/2
    assert (1.35 if order else .85) < half < (1.60 if order else 1.05)
    assert .14 <= rules['rise'] <= .175 and d/2-head >= 2
    solids = [(p.role, bounds(p)) for p in doc.placements]
    for axis, (lo, hi) in enumerate(((-w/2, w/2), (0, h), (-d/2, d/2))):
        assert min(b[axis][0] for _, b in solids) == pytest.approx(lo)
        assert max(b[axis][1] for _, b in solids) == pytest.approx(hi)

    # Sample away from joint lines; the route has continuous support to grade
    # and no members above any tread or either landing.
    for i in range(-1, rules['risers']):
        z = foot+(i+.41)*GOING
        for x in (-half+.07, .13, half-.07):
            layers = sorted((ya, yb) for _, ((xa, xb), (ya, yb), (za, zb)) in solids
                            if xa < x < xb and za < z < zb)
            assert layers[0][0] == pytest.approx(0)
            assert all(a[1] == pytest.approx(b[0]) for a, b in zip(layers, layers[1:]))
            assert layers[-1][1] == pytest.approx(LOW+(i+1)*rules['rise'])


def test_replay_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.metadata['quay_rules']['stair_width'] != build_document(
        replace(req, seed=24)).metadata['quay_rules']['stair_width']
    assert describe_product(PRODUCT)['architect_id'] == 'quay'
    tread = next(p for p in doc.placements if p.role == 'tread')
    others = [p for p in doc.placements if p.id != tread.id]
    for placements in (others, others+[replace(tread, position=(0, 1, 0))], [*doc.placements, tread]):
        assert not next(rule_checks(replace(doc, placements=placements), None))[1]


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'landing-profile=broad-landing',
                          '--bundle', str(tmp_path/'quay'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'tuff', 'travertine'}
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((7.4, 2.2, 9.5), abs=1e-5)
