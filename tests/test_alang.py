from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.alang import PRODUCT, PROFILES, SIZE, VARIANTS, Alang, rule_checks
from core.architecture.historic import extent
from core.architecture.members import oversized


@pytest.mark.parametrize('w,h,d,sweep', tuple(product(*SIZE.values(), PROFILES)))
def test_roof_envelope_and_raised_bin(w, h, d, sweep):
    granary = Alang(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, parameters={'sweep': sweep}))
    doc = granary.compose()
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((w,h,d))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    ridge = [p for p in doc.placements if p.role == 'ridge' and p.position[0] > 0]
    tops = [p.position[1]+p.dimensions[1]/2 for p in ridge]
    assert tops == pytest.approx(tops[::-1])
    assert all(a > b for a, b in zip(tops[:len(tops)//2-1], tops[1:len(tops)//2]))
    posts = {(p.position[0], p.position[2]) for p in doc.placements if p.role == 'post'}
    feet = {(p.position[0], p.position[2]) for p in doc.placements if p.role == 'foot'}
    assert posts == feet and len(posts) >= 6
    assert all(abs(x) > w/2-.80 for x,z in posts)
    assert max(p.position[1]+p.dimensions[1]/2 for p in doc.placements if p.role == 'ladder') == pytest.approx(1.62)


def test_growth_replay_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'sweep': PROFILES[0]})
    doc = Alang(req).compose()
    assert doc.fingerprint() == Alang(req).compose().fingerprint()
    assert Alang(req).layout()[0] != Alang(replace(req, seed=52)).layout()[0]
    assert Alang(req).layout()[0] < Alang(replace(req, parameters={'sweep': PROFILES[1]})).layout()[0]
    short, long = (Alang(replace(req, depth=d)).compose() for d in SIZE['depth'])
    for role in ('post', 'rafter', 'shake'):
        assert sum(p.role == role for p in short.placements) < sum(p.role == role for p in long.placements)
    chord = next(p for p in doc.placements if p.role == 'ridge')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != chord.id])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {'continuous_swept_ridge'}
    blocker = replace(chord, position=(0,2.1,-2.65))
    damaged = replace(doc, placements=doc.placements+[blocker])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {
        'continuous_swept_ridge', 'clear_bin_hatch'}


def test_cli_bundle(tmp_path):
    run = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','23',
                          '--variant',VARIANTS[1],'--param','sweep=high-sweep',
                          '--bundle',str(tmp_path/'alang'),'--json-summary'],
                         capture_output=True,text=True,timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'alang'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb','architecture','construction','manifest','physics','quality'}
    assert all(Path(path).stat().st_size > 0 for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((4.6,6.8,8), abs=1e-5)
