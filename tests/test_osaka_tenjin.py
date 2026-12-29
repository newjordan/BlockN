from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.osaka_tenjin import members, coupling
from core.architecture.timber_monuments import builder


def seat(parts,draw):
    beam = parts[0]
    assert np.allclose(beam.bounds,[[-7,-.26,-.24],[7,.26,.24]])
    for s,stand,key in zip((-1,1),parts[1::2],parts[2::2]):
        assert np.allclose(stand.bounds-[6*s,0,0],[[-.4,-.65,-.68],[.4,.65,.68]])
        for y,z in product((-.26,.26),(-.24,.24)):
            for x in (5.6,6.4):
                assert np.linalg.norm(stand.vertices-[s*x,y,z],axis=1).min()<1e-9
        for y,z in product((-.14,.14),(-.24,.24)):
            for x in (6.4,6.65-.16*z):
                assert np.linalg.norm(beam.vertices-[s*x,y,z],axis=1).min()<1e-9
        for z in (-.6,.6):
            end = key.vertices[np.isclose(key.vertices[:,2],z-draw)]
            assert len(end)==4
            assert np.allclose(np.sort(s*end[:,0]),[6.4,6.4,6.65-.16*z,6.65-.16*z])
            assert np.allclose(np.sort(end[:,1]),[-.14,-.14,.14,.14])
        # Linear taper gives constant clearance over the remaining overlap.
        for z in (-.24,min(.24,.6-draw)):
            if z>=-.24 and z<=.6-draw:
                outer = key.vertices[s*key.vertices[:,0]>6.4]
                x = np.interp(z,*zip(*sorted((p[2],s*p[0]) for p in outer)))
                assert 6.65-.16*z-x==pytest.approx(.16*draw)


@pytest.mark.parametrize('step',range(26))
def test_extraction(step):
    parts = [m for _,m in coupling(step/25)]
    seat(parts,step/25)
    assert all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(14*.52*.48-2*.25*.28*.48)


@pytest.mark.parametrize('j,d',list(product(range(5),range(3))))
def test_damage(j,d):
    parts = [m for _,m in coupling()]
    parts[j].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        seat(parts,0)


def test_reversed_key():
    parts = [m for _,m in coupling()]
    parts[2].vertices[:,2] *= -1
    parts[2].invert()
    with pytest.raises(AssertionError):
        seat(parts,0)


def test_river():
    assert builder('osaka_tenjin') is members
    n = Counter(r for r,_ in members())
    assert n['crossbeam']==77 and n['tusk']==n['chock']==154
    assert n['rib']==231 and n['keel']==7560 and n['rafter']==4410
