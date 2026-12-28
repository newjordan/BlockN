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
from core.architecture.limonaia import Limonaia, PRODUCT, SEASONAL, SEASONS, SIZE, VARIANTS, rule_checks
from core.architecture.members import oversized


def request(season, variant=VARIANTS[0], size=(14, 5.4, 5.5)):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                        variant=variant, parameters={'season': season})


@pytest.mark.parametrize('size', list(product(*SIZE.values())))
@pytest.mark.parametrize('season,variant', list(zip(SEASONS, VARIANTS)))
def test_envelope(season, variant, size):
    w, h, d = size
    doc = Limonaia(request(season, variant, size)).compose()
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=2e-6)
    assert hi == pytest.approx((w/2, h, d/2), abs=2e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    roles = {p.role for p in doc.placements}
    assert roles & SEASONAL == (SEASONAL if season == SEASONS[1] else set())


def test_growth_seasonal_conversion_and_damage():
    req = request(SEASONS[0])
    summer = Limonaia(req).compose()
    winter = Limonaia(request(SEASONS[1])).compose()
    assert summer.placements == [p for p in winter.placements if p.role not in SEASONAL]
    assert Limonaia(req).compose().fingerprint() == summer.fingerprint()
    assert Limonaia(replace(req, seed=11)).compose().fingerprint() != summer.fingerprint()
    assert len(Limonaia(replace(req, width=24)).compose().metadata['limonaia_rules']['bays']) > len(
        summer.metadata['limonaia_rules']['bays'])
    for seed in range(4):
        assert all(ok for _, ok, *_ in rule_checks(Limonaia(roll_request(PRODUCT, seed)).compose(), None))
    pane = next(p for p in winter.placements if p.role == 'pane')
    damaged = replace(winter, placements=[p for p in winter.placements if p.id != pane.id])
    assert [code for code, ok, *_ in rule_checks(damaged, None) if not ok] == ['seasonal_enclosure']
    sill = next(p for p in summer.placements if p.role == 'sill')
    raised = replace(sill, position=(sill.position[0], 1., sill.position[2]))
    damaged = replace(summer, placements=[raised if p.id == sill.id else p for p in summer.placements])
    assert [code for code, ok, *_ in rule_checks(damaged, None) if not ok] == ['clear_summer_front']


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '71',
                          '--variant', VARIANTS[1], '--param', 'season=winter-covered',
                          '--bundle', str(tmp_path/PRODUCT), '--json-summary'], check=True,
                         capture_output=True, text=True, timeout=30)
    assert not run.stderr
    summary = json.loads(run.stdout)
    assert (summary['quality'], summary['architect']) == ('pass', 'limonaia')
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'construction', 'manifest', 'physics', 'quality'}
    assert all(Path(p).stat().st_size for p in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((14, 5.4, 5.5), abs=1e-5)
