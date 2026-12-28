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
from core.architecture.kura import Kura, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.members import oversized


@pytest.mark.parametrize('w,h,d,skirt', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_fitted_members(w, h, d, skirt):
    kura = Kura(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                             seed=19, parameters={'skirt': skirt}))
    doc = kura.compose()
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((w,h,d))
    assert not oversized(doc.placements)
    assert all(c.status == 'pass' for c in ashlar_checks(doc))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    diamonds = [p for p in doc.placements if p.role == 'diamond']
    assert max(p.position[1]+p.dimensions[1]/2 for p in diamonds) == pytest.approx(kura.skirt())
    assert all(p.dimensions[0] <= .58 and p.dimensions[2] <= .58 for p in diamonds)


def test_replay_growth_and_damage():
    req = BuildRequest(product=PRODUCT, seed=19, parameters={'skirt': PROFILES[0]})
    doc = Kura(req).compose()
    assert doc.fingerprint() == Kura(req).compose().fingerprint()
    lattice = lambda r: list(Kura(r).diamonds())
    assert lattice(req) != lattice(replace(req, seed=37))
    assert len(lattice(replace(req, depth=11))) > len(lattice(replace(req, depth=5.2)))
    tile = next(p for p in doc.placements if p.role == 'diamond')
    _,z,_ = Kura(req).layout()
    moved = replace(tile, position=(0,1.3,-z))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != tile.id]+[moved])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'clear_storehouse_entrance', 'complete_namako_lattice'}


def test_cli_export(tmp_path):
    run = subprocess.run([sys.executable,'-m','blockn','make',PRODUCT,'--seed','19',
                          '--variant',VARIANTS[1],'--param','skirt=high-skirt',
                          '--bundle',str(tmp_path/'kura'),'--json-summary'],
                         capture_output=True,text=True,timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass' and report['architect'] == 'kura'
    files = report['artifacts']
    assert set(files) == {'glb','architecture','quality','construction','manifest','physics'}
    assert all(Path(path).stat().st_size for path in files.values())
    assert trimesh.load_scene(files['glb']).extents == pytest.approx((5.6,5.3,7.5), abs=1e-5)


def test_seated_frame_damage():
    doc = Kura(BuildRequest(product=PRODUCT, seed=17)).compose()
    for role in ('post','tie','strut','purlin','jamb','lintel'):
        piece = next(p for p in doc.placements if p.role == role)
        rest = [p for p in doc.placements if p.id != piece.id]
        x,y,z = piece.position
        for parts in (rest, rest+[replace(piece, position=(x,y+.12,z))]):
            damaged = replace(doc, placements=parts)
            assert 'storehouse_frame' in {k for k,ok,*_ in rule_checks(damaged,None) if not ok}


@pytest.mark.parametrize('state,centres', [('open',(-1.07,1.07)), ('left-open',(-1.07,.37)),
                                          ('right-open',(-.37,1.07)), ('shut',(-.37,.37))])
def test_sliding_leaves(state, centres):
    kura = Kura(BuildRequest(product=PRODUCT, seed=17, parameters={'sliding-doors':state}))
    doc = kura.compose()
    assert all(ok for _,ok,*_ in rule_checks(doc,None))
    shoes = [p for p in doc.placements if p.role == 'shoe']
    assert [p.position[0] for p in shoes] == pytest.approx(centres)
    for shoe in shoes:
        boards = [p for p in doc.placements if p.role == 'board'
                  and abs(p.position[0]-shoe.position[0]) < .37]
        assert len(boards) == 5
        assert sum(p.dimensions[0] for p in boards) == pytest.approx(shoe.dimensions[0])
        for p in boards:
            assert p.position[1]-p.dimensions[1]/2 == pytest.approx(shoe.position[1]+shoe.dimensions[1]/2)
    if state != 'open':
        return
    for role in ('shoe','board','strap','guide','threshold'):
        part = next(p for p in doc.placements if p.role == role)
        rest = [p for p in doc.placements if p.id != part.id]
        for pieces in (rest,rest+[replace(part,position=(0,1,-kura.layout()[1]-.12))]):
            bad = replace(doc,placements=pieces)
            failed = {k for k,ok,*_ in rule_checks(bad,None) if not ok}
            assert 'sliding_door_fit' in failed
            if len(pieces) > len(rest):
                assert 'clear_storehouse_entrance' in failed
