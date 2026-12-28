from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.nightstair import BASE, GUARD, NightStair, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                           variant=VARIANTS[PROFILES.index(profile)], parameters={'flight-profile': profile})
    model = NightStair(request)
    steps, riser, going, start = model.layout()
    assert riser <= .18
    assert start+d/2 > .8 and d/2-start-(steps-1)*going > 1
    walk = sorted({(b[4], b[5], b[3]) for role, b in model.members() if role in ('tread', 'landing')})
    assert len({b[2] for b in walk}) == steps
    assert sorted({b[2] for b in walk}) == pytest.approx([BASE+(i+1)*riser for i in range(steps)])
    assert [b[0] for b in walk[1:]] == pytest.approx([b[1] for b in walk[:-1]])
    assert walk[-1][2]+GUARD == pytest.approx(h)
    result = build(request)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)


def test_seed_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'flight-profile': PROFILES[0]})
    model = NightStair(request)
    doc = model.compose()
    assert doc.fingerprint() == NightStair(request).compose().fingerprint()
    assert model.layout()[2] != NightStair(replace(request, seed=24)).layout()[2]
    assert NightStair(replace(request, height=4.4)).layout()[0] > model.layout()[0]

    def failures(placements):
        return {code for code, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok}

    tread = next(p for p in doc.placements if p.role == 'tread')
    assert failures([p for p in doc.placements if p.id != tread.id]) == {'night_stair_bond'}
    raised = replace(tread, position=(tread.position[0], tread.position[1]+.4, tread.position[2]))
    assert failures([raised if p.id == tread.id else p for p in doc.placements]) == {'night_stair_clear_flight'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'flight-profile=easy-going',
                          '--bundle', str(tmp_path/'night-stair'), '--json-summary'],
                         capture_output=True, text=True, timeout=30, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((2.8, 3.55, 9.8), abs=1e-5)
