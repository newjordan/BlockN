from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.figlina import DECK, PATTERNS, PRODUCT, SIZE, VARIANTS, Figlina, rule_checks


@pytest.mark.parametrize('width,height,depth,rhythm', list(product(*SIZE.values(), PATTERNS)))
def test_envelope(width, height, depth, rhythm):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth, seed=23,
                                variant=VARIANTS[PATTERNS.index(rhythm)],
                                parameters={'flue-rhythm': rhythm}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)


def test_layout_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'flue-rhythm': PATTERNS[0]})
    kiln = Figlina(request)
    *_, ribs, gaps = kiln.layout()
    assert len(Figlina(replace(request, depth=7.2)).layout()[-2]) > len(ribs)
    assert len(Figlina(replace(request, width=4.2)).layout()[-1]) > len(gaps)
    document = kiln.compose()
    assert document.fingerprint() == Figlina(request).compose().fingerprint()

    def failures(parts):
        altered = replace(document, placements=parts)
        return {code for code, ok, *_ in rule_checks(altered, None) if not ok}

    for role, check in [('voussoir', 'figlina_complete_arches'), ('grate', 'figlina_fitted_grate')]:
        member = next(p for p in document.placements if p.role == role)
        assert failures([p for p in document.placements if p.id != member.id]) == {check}
    filler = replace(document.placements[0], id='plug', dimensions=(.08, DECK, .08),
                     position=(gaps[0], kiln.h-.76-DECK/2, (ribs[0]+ribs[1])/2))
    assert failures([*document.placements, filler]) == {'figlina_open_floor_ports'}


def test_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', VARIANTS[1], '--param', 'flue-rhythm=wide-spaced',
                          '--bundle', str(tmp_path/'kiln'), '--json-summary'], capture_output=True,
                         text=True, timeout=40, check=True)
    summary = json.loads(run.stdout)
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((3.4, 3.5, 5.2), abs=1e-5)
