from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tokoname_honoo import register, screen
from core.architecture.timber_monuments import builder


def fit(parts):
    rack,guide,dog = parts
    foot = dog.vertices[np.isclose(dog.vertices[:,1],.16)]
    assert len(foot)==4
    assert dog.bounds[1,1]==pytest.approx(.6)
    for x,y,z in foot:
        for mesh,levels,w in [(rack,[y,.28],np.sign(z)*.12),(guide,[.28,.5],z)]:
            for h in levels:
                assert np.linalg.norm(mesh.vertices-[x,h,w],axis=1).min()<1e-9


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in register(1)]
    fit(parts)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts)


def test_damper():
    for index in range(3):
        parts = list(screen(index))
        meshes = [m for _,m in parts[:3]]
        fit(meshes)
        assert all(m.is_volume for m in meshes)
        assert sum(m.volume for m in meshes)==pytest.approx(
            (6.24*.28-3*.06*.12)*.24+6.8*.22*.48+.06*.12*.16+.2*.1*.16)
        fixed,slide = [[m.bounds[:,0] for r,m in parts if r==role] for role in ('fixed','slide')]
        gaps = [b[0]-a[1] for a,b in zip(slide,fixed[1:])]
        assert gaps==pytest.approx([.24-.12*index]*12)
    for i in (-1,.5,3):
        with pytest.raises(ValueError):
            list(screen(i))


def test_precinct():
    c = Counter(r for r,_ in builder('tokoname_honoo')())
    assert c['dog']==c['rack']==c['mast']==28
    assert c['slide']==c['fixed']==364 and c['ascent']==180
    assert c['clay']+c['ash']==18620 and c['kawara']==40096
