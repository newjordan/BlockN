from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.padippura import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_limits_and_clearway(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'eave-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    rules = result.document.metadata['padippura_rules']
    assert rules['passage_height'] >= 2.4
    for p in result.document.placements:
        if p.position[1]-p.dimensions[1]/2 < 2.4:
            assert abs(p.position[0])-p.dimensions[0]/2 >= rules['passage_width']/2-1e-6
    assert len([p for p in result.document.placements if p.role == 'hip']) == 4


def test_seed_profiles_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'eave-profile': PROFILES[0]})
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    other = build_document(replace(req, seed=24))
    wide = build_document(replace(req, parameters={'eave-profile': PROFILES[1]}))
    assert other.metadata['padippura_rules']['roof_pitch'] != doc.metadata['padippura_rules']['roof_pitch']
    assert wide.metadata['padippura_rules']['eave_overhang'] > doc.metadata['padippura_rules']['eave_overhang']
    assert describe_product(PRODUCT)['architect_id'] == 'padippura'
    hip = next(p for p in doc.placements if p.role == 'hip')
    without = [p for p in doc.placements if p.id != hip.id]
    for parts in (without, without+[replace(hip, position=(0, 1, 0))]):
        assert not next(rule_checks(replace(doc, placements=parts), None))[1]


def test_cli_bundle(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant', VARIANTS[1], '--param', 'eave-profile=wide-eaves',
                             '--bundle', str(tmp_path/PRODUCT), '--json-summary'],
                            capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(result.stdout)
    assert not result.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'laterite', 'hardwood', 'clay-roof-tile'}
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((4.6, 5.6, 7.), abs=1e-5)
