from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.mithraeum import Mithraeum, PRODUCT, PROFILES, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'vault-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23)
    hall = Mithraeum(req)
    doc = hall.compose()
    assert doc.fingerprint() == Mithraeum(req).compose().fingerprint()
    assert hall.layout()[2] != Mithraeum(replace(req, seed=24)).layout()[2]
    assert Mithraeum(replace(req, depth=16)).layout()[3] > hall.layout()[3]
    assert Mithraeum(replace(req, parameters={'vault-profile': PROFILES[1]})).layout()[1] > hall.layout()[1]
    assert describe_product(PRODUCT)['architect_id'] == 'mithraeum'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    wedge = next(p for p in doc.placements if p.role == 'vault')
    missing = replace(doc, placements=[p for p in doc.placements if p.id != wedge.id])
    assert {c for c, ok, *_ in rule_checks(missing, None) if not ok} == {'mithraeum_vault_bond'}
    plug = replace(wedge, id='plug', role='obstruction', position=(0, 1, 0))
    blocked = replace(doc, placements=[*doc.placements, plug])
    assert {c for c, ok, *_ in rule_checks(blocked, None) if not ok} == {'mithraeum_aisle'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'limestone-and-buff-brick', '--param', 'vault-profile=round-headed',
                          '--bundle', str(tmp_path/'mithraeum'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5, 4.4, 10), abs=1e-5)
