from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.oratory import Oratory, PRODUCT, PROFILES, SIZE, WALL, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_corbelling(w, h, d, profile):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                       parameters={'roof-profile': profile})
    result = build(req)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    beds, _ = Oratory(req).layout()
    assert all(0 < x1-x2 < WALL/3 and 0 < y2-y1 <= .210001
               for (x1, y1), (x2, y2) in zip(beds, beds[1:]))
    roof = [p for p in result.document.placements if p.role == 'corbel']
    assert all(p.dimensions[2] <= .720001 for p in roof)


def test_replay_growth_and_damage():
    req = roll_request(PRODUCT, 23)
    assert req == roll_request(PRODUCT, 23)
    doc = Oratory(req).compose()
    assert doc.fingerprint() == Oratory(req).compose().fingerprint()
    assert Oratory(req).layout()[1] != Oratory(replace(req, seed=24)).layout()[1]
    short, long = [Oratory(replace(req, depth=d)).compose() for d in SIZE['depth']]
    assert sum(p.role == 'corbel' for p in long.placements) > sum(p.role == 'corbel' for p in short.placements)
    roof = next(p for p in doc.placements if p.role == 'corbel')
    paver = next(p for p in doc.placements if p.role == 'paving')
    plug = replace(paver, id='blocked', position=(0, 1.45, req.depth/2-.1), dimensions=(.1, .1, .1))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != roof.id]+[plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_corbel_bond', 'east_light'}
    shifted = replace(roof, position=(roof.position[0], roof.position[1]+.1, roof.position[2]))
    displaced = replace(doc, placements=[shifted if p.id == roof.id else p for p in doc.placements])
    assert not next(rule_checks(displaced, None))[1]


def test_export_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'warm-sandstone', '--param', 'roof-profile=boat-batter',
                          '--bundle', str(tmp_path/'oratory'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    artifacts = summary['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((4.5, 4.4, 6.5), abs=1e-5)
