from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.natatio import BASE, FINISH, Natatio, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), ('long-tread', 'short-tread'))))
def test_envelope(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'entry-profile': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_flight_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'entry-profile': 'long-tread'})
    pool = Natatio(request)
    flight = pool.layout()
    heights = [y for _, _, _, y in flight] + [BASE+FINISH]
    risers = [a-b for a, b in zip(heights, heights[1:])]
    assert all(0 < value <= .18+1e-10 for value in risers)
    assert risers == pytest.approx([risers[0]] * len(risers))
    assert len(Natatio(replace(request, height=2.1)).layout()) > len(flight)
    assert Natatio(replace(request, seed=24)).layout() != flight
    assert Natatio(replace(request, parameters={'entry-profile': 'short-tread'})).layout()[-1][2] < flight[-1][2]
    document = pool.compose()
    assert document.fingerprint() == Natatio(request).compose().fingerprint()
    tread = next(p for p in document.placements if p.role == 'tread')
    missing = replace(document, placements=[p for p in document.placements if p != tread])
    shifted = replace(tread, position=(tread.position[0], tread.position[1]-.03, tread.position[2]))
    displaced = replace(document, placements=[shifted if p == tread else p for p in document.placements])
    plug = replace(tread, id='plug', role='retaining_wall', position=(0, .6, 2), dimensions=(.2, .2, .2))
    blocked = replace(document, placements=[*document.placements, plug])
    for broken, code in ((missing, 'natatio_treads'), (displaced, 'natatio_treads'),
                         (blocked, 'natatio_open_basin')):
        assert {name for name, ok, *_ in rule_checks(broken, None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'limestone-and-terracotta', '--param', 'entry-profile=short-tread',
                          '--bundle', str(tmp_path/'pool'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.5, 1.6, 10), abs=1e-5)
