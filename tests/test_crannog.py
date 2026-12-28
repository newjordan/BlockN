from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.crannog import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized


def request(profile=PROFILES[0], variant=VARIANTS[0], size=(7.5, 7, 16)):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'deck': profile})


@pytest.mark.parametrize('size', list(product(*SIZE.values())))
@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_envelope_and_clearance(size, profile, variant):
    w, h, d = size
    doc = build_document(request(profile, variant, size))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert doc.metadata['crannog_rules']['deck_height'] == (1.25 if profile == PROFILES[0] else 1.95)


def test_seeded_growth_and_damage():
    req = request()
    doc = build_document(req)
    assert build_document(req).fingerprint() == doc.fingerprint()
    assert build_document(replace(req, seed=32)).fingerprint() != doc.fingerprint()
    base = doc.metadata['crannog_rules']
    longer = build_document(replace(req, depth=22)).metadata['crannog_rules']
    wider = build_document(replace(req, width=9)).metadata['crannog_rules']
    assert longer['causeway_bays'] > base['causeway_bays']
    assert longer['wall_bays'] == base['wall_bays']
    assert wider['wall_bays'] > base['wall_bays']
    for seed in range(3):
        rolled = build_document(roll_request(PRODUCT, seed))
        assert all(ok for _, ok, *_ in rule_checks(rolled, None))
    board = next(p for p in doc.placements if p.role == 'bridge_board')
    moved = replace(board, position=(0, base['deck_height']+.2, board.position[2]))
    damaged = replace(doc, placements=[moved if p.id == board.id else p for p in doc.placements])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'clear_causeway', 'continuous_causeway'}


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_cli_bundle(tmp_path, profile, variant):
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                             '--variant', variant, '--param', f'deck={profile}', '--bundle',
                             str(tmp_path/PRODUCT), '--json-summary'], check=True, capture_output=True,
                            text=True, timeout=60)
    assert not result.stderr
    summary = json.loads(result.stdout)
    assert (summary['quality'], summary['architect']) == ('pass', 'crannog')
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((7.5, 7, 16), abs=1e-5)
