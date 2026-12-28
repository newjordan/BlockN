import json
import subprocess
import sys
from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.peristyle import PRODUCT, SIZE, VARIANTS, Peristyle, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'gallery-depth': 'deep'}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_rules():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'gallery-depth': 'compact'})
    arch = Peristyle(req)
    doc = arch.compose()
    assert Peristyle(req).compose().fingerprint() == doc.fingerprint()
    assert Peristyle(replace(req, depth=20)).layout()[1][1] > arch.layout()[1][1]
    assert len({Peristyle(replace(req, seed=i)).layout()[2] for i in range(6)}) > 1
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    bases = [p for p in doc.placements if p.role == 'base']
    assert len(bases) == len({p.position for p in bases}) == sum(arch.layout()[1])
    drum = next(p for p in doc.placements if p.role == 'drum')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != drum.id])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'complete_colonnade'}
    blocked = replace(doc, placements=[*doc.placements, replace(drum, id='blocker', position=(0, 2, 0))])
    assert {code for code, ok, *_ in rule_checks(blocked, None) if not ok} == {'complete_colonnade', 'open_court'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'gallery-depth=deep',
                          '--bundle', str(tmp_path/'peristyle'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((12, 4.5, 15), abs=1e-5)
