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
from core.architecture.okinawa import GATES, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


def request(gate=GATES[0], variant=VARIANTS[0], size=(12., 4.6, 11.)):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'gate': gate})


@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('gate,variant', tuple(zip(GATES, VARIANTS)))
def test_envelope(size, gate, variant):
    w, h, d = size
    doc = build_document(request(gate, variant, size))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=2e-6)
    assert hi == pytest.approx((w/2, h, d/2), abs=2e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))


def test_layout_growth_and_damage():
    req = request()
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    rules = doc.metadata['okinawa_rules']
    assert build_document(replace(req, seed=43)).metadata['okinawa_rules']['gate_center'] != rules['gate_center']
    assert build_document(request(GATES[1])).metadata['okinawa_rules']['gate_center'] == -rules['gate_center']
    wide = build_document(replace(req, width=16)).metadata['okinawa_rules']
    assert wide['post_bays'] > rules['post_bays'] and sum(wide['tile_counts']) > sum(rules['tile_counts'])
    for seed in range(4):
        assert all(ok for _, ok, *_ in rule_checks(build_document(roll_request(PRODUCT, seed)), None))
    tile = next(p for p in doc.placements if p.role == 'tile')
    screen = next(p for p in doc.placements if p.role == 'screen')
    blocker = replace(screen, position=(rules['gate_center'], .7, -5.2))
    damaged = replace(doc, placements=[p for p in doc.placements if p.role != 'screen' and p.id != tile.id]+[blocker])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'screened_gate', 'clear_turns', 'tiled_hips'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--param', 'gate=west-gate', '--variant', VARIANTS[1],
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'], check=False,
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass', 'okinawa')
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((12., 4.6, 11.), abs=1e-5)
