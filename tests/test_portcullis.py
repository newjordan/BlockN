from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.portcullis import Portcullis, PRODUCT, SIZE, STATES, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d,state', list(product(*SIZE.values(), STATES)))
def test_size_and_gate_clearance(w, h, d, state):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       variant=VARIANTS[STATES.index(state)], parameters={'gate-position': state})
    model = Portcullis(req)
    half, head, lift = model.layout()
    for role, (x0, x1, y0, y1, z0, z1) in model.members():
        if role in ('jamb', 'guide'):
            assert x1 <= -half+1e-9 or x0 >= half-1e-9
        if role in ('lintel', 'coping'):
            assert y0 >= head and (z1 <= -.17+1e-9 or z0 >= .17-1e-9)
        if role in ('rail', 'stile', 'shoe'):
            assert -.17 <= z0 < z1 <= .17 and y1 < h
            if state == 'raised':
                assert y0 > head
            elif role == 'shoe':
                assert y0 == 0
    assert (lift > 0) == (state == 'raised')
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'gate-position': 'raised'})
    model = Portcullis(req)
    doc = model.compose()
    assert doc.fingerprint() == Portcullis(req).compose().fingerprint()
    assert model.layout()[0] != Portcullis(replace(req, seed=24)).layout()[0]
    assert sum(role == 'stile' for role, _ in Portcullis(replace(req, width=7.2)).members()) > sum(
        role == 'stile' for role, _ in model.members())
    rail = next(p for p in doc.placements if p.role == 'rail')
    missing = replace(doc, placements=[p for p in doc.placements if p.id != rail.id])
    dropped = replace(rail, position=(rail.position[0], 1.0, rail.position[2]))
    displaced = replace(doc, placements=[dropped if p.id == rail.id else p for p in doc.placements])
    assert {key for key, ok, *_ in rule_checks(missing, None) if not ok} == {'portcullis_members'}
    assert {key for key, ok, *_ in rule_checks(displaced, None) if not ok} == {'portcullis_alignment'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-oak', '--param', 'gate-position=raised',
                          '--bundle', str(tmp_path/'gate'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.4, 7.3, 2.1), abs=1e-5)
