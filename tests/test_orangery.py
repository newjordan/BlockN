from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.orangery import SASHES, PRODUCT, SIZE, Orangery, rule_checks


@pytest.mark.parametrize('w,h,d,sash', list(product(*SIZE.values(), SASHES)))
def test_envelope(w, h, d, sash):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                parameters={'sash-pattern': sash}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d), abs=1e-5)


def test_grammar():
    req = BuildRequest(product=PRODUCT, seed=23, width=7, height=6, parameters={'sash-pattern': SASHES[0]})
    model = Orangery(req)
    doc = model.compose()
    assert doc.fingerprint() == Orangery(req).compose().fingerprint()
    assert model.layout()[-1] != Orangery(replace(req, seed=24)).layout()[-1]
    wider = Orangery(replace(req, width=19))
    assert wider.layout()[3] > model.layout()[3]
    assert wider.layout()[3] % 2 == 1
    assert describe_product(PRODUCT)['architect_id'] == 'orangery'
    assert roll_request(PRODUCT, 37) == roll_request(PRODUCT, 37)
    pane = next(p for p in doc.placements if p.role == 'glass')
    edited = replace(doc, placements=[p for p in doc.placements if p.id != pane.id])
    assert {c for c, ok, *_ in rule_checks(edited, None) if not ok} == {'orangery_sashes'}
    plug = replace(pane, id='plug', role='obstruction', position=(0, 1.4, model.layout()[0]+.15))
    edited = replace(doc, placements=[*doc.placements, plug])
    assert {c for c, ok, *_ in rule_checks(edited, None) if not ok} == {'orangery_entry'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'buff-brick-and-clay', '--param', 'sash-pattern=eight-light',
                          '--bundle', str(tmp_path/'orangery'), '--json-summary'],
                         capture_output=True, text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert not run.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((11, 4.8, 4.4), abs=1e-5)
