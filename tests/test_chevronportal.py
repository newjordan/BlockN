from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.chevronportal import (
    FLOOR, PRODUCT, PROFILES, SIZE, SPRING, VARIANTS, build_document, rule_checks,
)
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_entry(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'carving': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    rule = result.document.metadata['chevronportal_rules']
    stones = [p for p in result.document.placements if p.role == 'voussoir']
    relief = [p for p in result.document.placements if p.role == 'chevron']
    assert len(stones) == rule['voussoirs']
    assert [p.parameters['stone'] for p in stones if p.parameters['keystone']] == [len(stones)//2]
    assert {(p.parameters['stone'], p.parameters['row']) for p in relief} == set(
        product(range(len(stones)), range(1+PROFILES.index(profile))))
    for p in result.document.placements:
        if p.role != 'flags' and p.position[1]-p.dimensions[1]/2 < SPRING-1e-6:
            assert abs(p.position[0])-p.dimensions[0]/2 >= rule['clear_span']/2-1e-6
    assert SPRING-FLOOR >= 1.85


def test_seed_and_missing_carving():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'carving': PROFILES[0]})
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.metadata['chevronportal_rules']['clear_span'] != build_document(
        replace(req, seed=24)).metadata['chevronportal_rules']['clear_span']
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    assert describe_product(PRODUCT)['architect_id'] == 'chevronportal'
    relief = next(p for p in doc.placements if p.role == 'chevron')
    rest = [p for p in doc.placements if p.id != relief.id]
    for placements in (rest, rest+[replace(relief, position=(0, 1, 0))], [*doc.placements, relief]):
        assert not next(rule_checks(replace(doc, placements=placements), None))[1]


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[0], '--param', 'carving=double-chevron',
                          '--bundle', str(tmp_path/'portal'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'limestone'}
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((4.8, 4.15, 1.65), abs=1e-5)
