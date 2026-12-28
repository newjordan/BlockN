from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.members import oversized
from core.architecture.stoa import PRODUCT, PROFILES, SIZE, VARIANTS, Stoa, rule_checks


@pytest.mark.parametrize('w,h,d,spacing', tuple(product(*SIZE.values(), PROFILES)))
def test_bays_and_envelope(w, h, d, spacing):
    stoa = Stoa(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                             seed=23, parameters={'spacing': spacing}))
    doc = stoa.compose()
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((w,h,d))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    lintels = sorted((p for p in doc.placements if p.role == 'lintel'), key=lambda p: p.position[0])
    columns = sorted(p.position[0] for p in doc.placements if p.role == 'capital' and p.block_type == 'CUBE')
    assert len(columns) == len(lintels)+1
    for p, a, b in zip(lintels, columns, columns[1:]):
        assert p.position[0] == pytest.approx((a+b)/2)
        assert p.dimensions[0] == pytest.approx(b-a)
    assert stoa.layout()[-1]-.32 >= 2.4


def test_growth_replay_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'spacing': PROFILES[0]})
    stoa = Stoa(req)
    doc = stoa.compose()
    assert doc.fingerprint() == Stoa(req).compose().fingerprint()
    assert stoa.layout() != Stoa(replace(req, seed=52)).layout()
    count = lambda r: len(Stoa(r).layout()[0])
    assert count(replace(req, width=26)) > count(replace(req, width=9))
    assert count(req) > count(replace(req, parameters={'spacing': PROFILES[1]}))
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    blocked = replace(lintel, position=(0, 1.5, 0))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != lintel.id]+[blocked])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {
        'continuous_colonnade_lintels', 'clear_market_walk'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                          '--variant',VARIANTS[1],'--param','spacing=wide-bays',
                          '--bundle',str(tmp_path/'stoa'),'--json-summary'],
                         capture_output=True,text=True,timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'stoa'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(path).stat().st_size > 0 for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((17,5.7,5.8), abs=1e-5)
