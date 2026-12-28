from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cloister import PRODUCT, SIZE, VARIANTS, Cloister, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_cloister_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[int(w == 6)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d))


def test_cloister_growth_damage_and_export(tmp_path):
    req = BuildRequest(product=PRODUCT, width=4.4, height=6.2, depth=14, seed=23,
                       variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == Cloister(doc.request).compose().fingerprint()
    bays, drop = Cloister(req).layout()
    assert len(Cloister(replace(req, depth=28)).layout()[0]) > len(bays)
    assert Cloister(replace(req, seed=24)).layout()[1] != drop
    stone = next(p for p in doc.placements if p.role == 'voussoir')
    assert stone.substance == 'sandstone'
    assert {p.substance for p in doc.placements if p.role == 'tile'} == {'clay-roof-tile'}
    pier = next(p for p in doc.placements if p.role == 'pier')
    # Block the arcade but not the axial walk.
    a,b = bays[0]
    plug = replace(pier, id='plug', position=(pier.position[0], 1, (a+b)/2))
    damaged = replace(doc, placements=[p for p in doc.placements if p != stone] + [plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'cloister_arches', 'cloister_clear_walk'}
    path = export_mesh_artifact(result.scene, tmp_path/'cloister.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((4.4, 6.2, 14), abs=1e-5)


def check_bent_bearings(doc):
    import numpy as np
    architect = Cloister(doc.request)
    bays, drop = architect.layout()
    stations = [bays[0][0]] + [b for _, b in bays]
    by_role = lambda role: [p for p in doc.placements if p.role == role]

    def vertices(p):
        return np.asarray(p.parameters['vertices']) * p.dimensions + p.position

    def offsets(p):
        x, y, _ = vertices(p).T
        return architect.h - drop*(.5-x/architect.w) - y

    assert len(by_role("rafter")) == 20
    for role, low, high in [('principal', .38, .59), ('purlin', .21, .38), ('rafter', .06, .21)]:
        members = by_role(role)
        assert members
        for p in members:
            assert sorted(offsets(p)) == pytest.approx([low]*4+[high]*4)
    for role in ('principal', 'corbel', 'brace'):
        assert sorted(p.position[2] for p in by_role(role)) == pytest.approx(stations)
    for z in stations:
        corbel, brace = [next(p for p in by_role(role) if abs(p.position[2]-z)<1e-6)
                         for role in ('corbel', 'brace')]
        top = corbel.position[1]+corbel.dimensions[1]/2
        foot = vertices(brace)[:,1] < top+.01
        assert foot.sum() == 4
        assert vertices(brace)[foot,1] == pytest.approx(top)
        assert max(abs(vertices(brace)[foot,0]-corbel.position[0])) < corbel.dimensions[0]/2
        assert offsets(brace)[~foot] == pytest.approx(.59)
    for role in ('plate', 'purlin'):
        runs = by_role(role)
        lines = {round(p.position[0],6) for p in runs}
        assert len(lines) == (2 if role=='plate' else 5)
        for x in lines:
            pieces = [p for p in runs if round(p.position[0],6)==x]
            assert [p.position[2]-p.dimensions[2]/2 for p in pieces] == pytest.approx(
                [-architect.d/2]+stations[1:-1])
            assert [p.position[2]+p.dimensions[2]/2 for p in pieces] == pytest.approx(
                stations[1:-1]+[architect.d/2])
            if role=='plate':
                for p in pieces:
                    assert sorted(offsets(p))[:4] == pytest.approx([.59]*4)


def test_range_bents_and_damage():
    doc = build(BuildRequest(product=PRODUCT, width=5.6, height=6.5, depth=12, seed=23)).document
    check_bent_bearings(doc)
    for role in ('principal','corbel','brace','purlin','plate','rafter'):
        p = next(p for p in doc.placements if p.role==role)
        x,y,z = p.position
        rest = [q for q in doc.placements if q.id != p.id]
        for parts in (rest, [replace(q,position=(x,y+.25,z+.35)) if q.id==p.id else q
                             for q in doc.placements]):
            with pytest.raises(AssertionError):
                check_bent_bearings(replace(doc,placements=parts))
