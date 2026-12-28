from collections import Counter
import numpy as np
import pytest
from core.architecture.matsushima_kaki import bearing, gangway
from core.architecture.timber_monuments import builder


def check(parts,offset):
    shaft,*ends = parts
    assert np.allclose(shaft.bounds,[[-1.5,-.12,offset-.12],[1.5,.12,offset+.12]])
    for s,(slot,pin,stop) in zip((-1,1),(ends[:3],ends[3:])):
        assert np.allclose(slot.centroid,[s*1.8,0,0])
        assert np.allclose(np.unique(slot.vertices[:,2]).round(4),[-.92,-.62,.62,.92])
        assert np.allclose(pin.centroid,[s*1.77,0,offset])
        assert np.allclose(stop.centroid,[s*2.12,0,offset])
        assert np.allclose(pin.bounds[:,1],[-.2,.2])
        assert abs(offset)+.2<=.62


@pytest.mark.parametrize('index',range(7))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.06)
def test_damage(index,shift):
    parts = [m for _,m in bearing(.31)]
    check(parts,.31)
    parts[index].apply_translation(shift)
    with pytest.raises(AssertionError):
        check(parts,.31)


def test_tide():
    for drop in np.linspace(1,5,41):
        parts = list(gangway(drop))
        shafts = [m.centroid for r,m in parts if r=='shaft']
        assert np.linalg.norm(shafts[1]-shafts[0])==pytest.approx(16)
        for i,(x,y,z) in enumerate(shafts):
            assert np.allclose([x,y],[0,-drop*i])
            for slot,pin in ((parts[7*i+j][1],parts[7*i+j+1][1]) for j in (1,4)):
                assert np.allclose(pin.centroid[1:],[y,z])
                assert np.allclose(pin.bounds[:,1],[y-.2,y+.2])
                assert abs(z-slot.centroid[2])<=.420001
        for r,m in parts:
            if r=='stringer':
                assert m.volume==pytest.approx(.32*(16.7*.56-2*.24**2))
                for center in shafts:
                    assert np.count_nonzero(np.isclose(np.linalg.norm(m.vertices[:,1:]-center[1:],axis=1),.12*2**.5))==8


def test_crown():
    c = Counter(r for r,_ in builder('matsushima_kaki')())
    assert c['gold']==9 and c['slot']==c['journal']==36
    assert c['kusabi']==600 and c['hashira']==300
    assert c['kawara']==9*4*32*16+21*4*27*5
