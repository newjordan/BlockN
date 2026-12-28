from collections import Counter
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
from core.architecture.svantower import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


def request(profile, size=(5.8, 17., 6.2)):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=VARIANTS[0], parameters={'crown': profile})


@pytest.mark.parametrize('profile,size', tuple(product(PROFILES, product(*SIZE.values()))))
def test_crown_at_size_limits(profile, size):
    w, h, d = size
    doc = build_document(request(profile, size))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert high == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    arches = Counter(p.parameters['opening_id'] for p in doc.placements if p.role == 'arch')
    assert len(arches) == (8 if profile == PROFILES[0] else 12)
    assert set(arches.values()) == {5}


def test_growth_and_damage():
    req = request(PROFILES[0])
    doc = build_document(req)
    assert build_document(req).fingerprint() == doc.fingerprint()
    assert build_document(replace(req, seed=81)).fingerprint() != doc.fingerprint()
    large = build_document(replace(req, height=21.))
    assert sum(p.role == 'wall' for p in large.placements) > sum(p.role == 'wall' for p in doc.placements)
    assert all(c[1] for c in rule_checks(build_document(roll_request(PRODUCT, 23)), None))
    removed = next(p for p in doc.placements if p.role == 'arch')
    damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p.id != removed.id])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['crown_light_0_0']


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_bundle(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', f'crown={profile}', '--variant', variant,
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0 and not run.stderr, run.stdout+run.stderr
    result = json.loads(run.stdout)
    assert (result['architect'], result['quality']) == ('svantower', 'pass')
    assert set(result['artifacts']) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in result['artifacts'].values())
    assert trimesh.load_scene(result['artifacts']['glb']).extents == pytest.approx((5.8, 17., 6.2))
