from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.lychgate import Lychgate, PRODUCT, SIZE, rule_checks


@pytest.mark.parametrize('w,h,d,pitch', list(product(*SIZE.values(), ('steep', 'moderate'))))
def test_envelope(w, h, d, pitch):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'roof-pitch': pitch}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_frame_rhythm_and_passage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'roof-pitch': 'steep'})
    arch = Lychgate(req)
    assert len(Lychgate(replace(req, depth=7.2)).layout()[2]) > len(arch.layout()[2])
    assert Lychgate(replace(req, parameters={'roof-pitch': 'moderate'})).layout()[3] < arch.layout()[3]
    assert len({Lychgate(replace(req, depth=5.5, seed=i)).layout()[2][1] for i in range(16)}) > 1
    doc = arch.compose()
    assert doc.fingerprint() == Lychgate(req).compose().fingerprint()
    brace = next(p for p in doc.placements if p.role == 'brace')
    post = next(p for p in doc.placements if p.role == 'post')
    plug = replace(post, id='plug', role='bench', position=(0, .25, 0), dimensions=(.4, .5, .4))
    for placements, code in (([p for p in doc.placements if p != brace], 'lychgate_braces'),
                             ([*doc.placements, plug], 'lychgate_clear_way')):
        assert {c for c, ok, *_ in rule_checks(replace(doc, placements=placements), None) if not ok} == {code}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'sandstone-and-slate', '--param', 'roof-pitch=moderate',
                          '--bundle', str(tmp_path/'gate'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((4.2, 4.8, 4.6), abs=1e-5)
