import json
from dataclasses import replace
from itertools import product
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.pompeianstreet import PRODUCT, SIZE, VARIANTS, PompeianStreet, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_extreme_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'crossings': 'paired'}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_growth_and_crossing_checks():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'crossings': 'central'})
    architect = PompeianStreet(req)
    doc = architect.compose()
    assert doc.fingerprint() == PompeianStreet(req).compose().fingerprint()
    assert doc.fingerprint() != PompeianStreet(replace(req, seed=24)).compose().fingerprint()
    edge, pitch, _, count, _ = architect.layout()
    assert PompeianStreet(replace(req, width=9)).layout()[3] > count
    assert len(PompeianStreet(replace(req, depth=24)).compose().placements) > len(doc.placements)
    stone = next(p for p in doc.placements if p.role == 'stepping_stone')
    blocker = replace(stone, id='plug', position=(-edge+.5*pitch, .46, 0), dimensions=(.2, .12, .4))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != stone.id]+[blocker])
    # The tagged inventory still exists but its placement blocks the crossing.
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'clear_crossing_gaps'}
    missing = replace(doc, placements=[p for p in doc.placements if p.id != stone.id])
    assert {code for code, ok, *_ in rule_checks(missing, None) if not ok} == {'complete_crossings'}
    for seed in range(10):
        rolled = roll_request(PRODUCT, seed)
        assert SIZE['height'][0] <= rolled.height <= SIZE['height'][1]
        assert all(ok for _, ok, *_ in rule_checks(PompeianStreet(rolled).compose(), None))


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'crossings=paired',
                          '--bundle', str(tmp_path/'street'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((6.4, .52, 12), abs=1e-5)
