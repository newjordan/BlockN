"""Architect contract and independent plan/GLB checks for the Kerala house."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.nalukettu import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


def request(profile, size=(14., 5.4, 17.), variant=VARIANTS[0]):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'plan': profile})


@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile', PROFILES)
def test_envelope_and_passages(size, profile):
    w, h, d = size
    doc = build_document(request(profile, size))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    span = (2.65, 3.4)[PROFILES.index(profile)]
    faces = defaultdict(list)
    for p in doc.placements:
        x, y, z = p.position
        a, b, c = (v/2 for v in p.dimensions)
        assert abs(x)-a >= w/2-span-1e-6 or abs(z)-c >= d/2-span-1e-6
        if p.role == 'tile':
            faces[p.parameters['wing'], p.parameters['slope']].append(p)
        if z-c < 0 and abs(x)-a < .65:
            assert y+b <= .28+1e-6 or y-b >= 2.42-1e-6
    assert set(faces) == set(product(range(4), ('outer', 'court')))
    for pieces in faces.values():
        bottom, top = extent(pieces)
        assert top[1] == pytest.approx(h)
        assert h-bottom[1] == pytest.approx(doc.metadata['nalukettu_rules']['roof_pitch']*span/2, abs=.04)


def test_growth_randomness_and_damage():
    req = request(PROFILES[0])
    doc = build_document(req)
    assert build_document(req).fingerprint() == doc.fingerprint()
    assert build_document(replace(req, seed=81)).metadata['nalukettu_rules']['roof_pitch'] != doc.metadata['nalukettu_rules']['roof_pitch']
    longer = build_document(replace(req, depth=21.))
    before, after = (Counter(p.role for p in d.placements) for d in (doc, longer))
    assert after['post'] > before['post'] and after['tile'] > before['tile']
    assert not oversized(build_document(roll_request(PRODUCT, 11)).placements)
    tile = next(p for p in doc.placements if p.role == 'tile')
    altered = replace(doc, metadata={}, placements=[replace(p, position=(0., 4., 0.)) if p.id == tile.id else p for p in doc.placements])
    assert [(code, ids) for code, ok, _, _, ids in rule_checks(altered, None) if not ok] == [
        ('open_court', [tile.id]), ('wing_assembly', [tile.id]),
    ]


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
def test_bundle(tmp_path, profile, variant):
    bundle = tmp_path/PRODUCT
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', f'plan={profile}', '--variant', variant,
                          '--bundle', str(bundle), '--json-summary'],
                         capture_output=True, text=True, timeout=25)
    assert run.returncode == 0 and not run.stderr, run.stdout+run.stderr
    result = json.loads(run.stdout)
    assert (result['quality'], result['architect']) == ('pass', 'nalukettu')
    assert set(result['artifacts']) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    for artifact in result['artifacts'].values():
        path = Path(artifact)
        assert path.is_file() and path.stat().st_size
    assert trimesh.load_scene(result['artifacts']['glb']).extents == pytest.approx((14., 5.4, 17.), abs=1e-5)
