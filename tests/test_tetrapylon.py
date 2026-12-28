from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.tetrapylon import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_open_court(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'crown-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    assert all(p.role == 'paving' or any(abs(p.position[i])-p.dimensions[i]/2 > .9 for i in (0, 2))
               for p in result.document.placements)


def test_seeded_catalog_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23)
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.metadata['tetrapylon_rules']['clear_span'] != build_document(
        replace(req, seed=24)).metadata['tetrapylon_rules']['clear_span']
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    assert describe_product(PRODUCT)['architect_id'] == 'tetrapylon'
    stone = next(p for p in doc.placements if p.role == 'voussoir')
    rest = [p for p in doc.placements if p.id != stone.id]
    assert not next(rule_checks(replace(doc, placements=rest), None))[1]
    obstruction = replace(stone, position=(0, .8, 0))
    assert not list(rule_checks(replace(doc, placements=[*rest, obstruction]), None))[1][1]


def test_cli_bundle(tmp_path):
    prefix = tmp_path/'tetrapylon'
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant', VARIANTS[1], '--param', 'crown-profile=stepped-cornice',
                             '--bundle', str(prefix), '--json-summary'], capture_output=True,
                            text=True, check=True, timeout=30)
    summary = json.loads(result.stdout)
    assert not result.stderr and summary['quality'] == 'pass'
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((9, 8, 9), abs=1e-5)
