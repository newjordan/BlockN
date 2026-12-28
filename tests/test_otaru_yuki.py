from collections import Counter
import numpy as np
import pytest
from core.architecture.otaru_yuki import cassette, bay
from core.architecture.timber_monuments import builder


def seated(parts):
    socket,slide,lo,hi = parts
    for x in (-.4,.4):
        for y in (-.24,.24):
            for z in (-.19,.19):
                for m in (socket,slide):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                        return False
    for x in (-.11,.11):
        for z in (-.62,.62):
            for key,s in [(lo,-1),(hi,1)]:
                for y in (.12*z,s*.12):
                    if not np.any(np.all(np.isclose(key.vertices,[x,y,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(index,shift):
    parts = [m for _,m in cassette()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_opposed_release():
    parts = [m for _,m in cassette()]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts),.8*1.6*.8+1.52*.48*.38+.44*.22*.24)
    lo,hi = parts[2:]
    for d in np.linspace(0,1.03,104):
        for key,s in [(lo,1),(hi,-1)]:
            v = key.vertices
            seam = v[np.abs(v[:,1])<.1]
            assert np.allclose(seam[:,1]-.12*(seam[:,2]+s*d),-s*.12*d)
            assert abs(key.bounds[:,1]).max()<=.12
    assert lo.bounds[0,2]+d>.4 and hi.bounds[1,2]-d<-.4
    lo.apply_transform(np.diag([-1,1,-1,1]))
    assert not seated(parts)


def test_spiral():
    counts = Counter(r for r,m in builder('otaru_yuki')())
    assert counts['slide']==counts['socket']==counts['ochre']==counts['jade']==144
    assert counts['tread']==1734 and counts['rib']==145*24
    assert counts['snow']+counts['seam']==144*144+1
    meshes = list(bay(0))
    roof = np.vstack([m.vertices for r,m in meshes if r in ('seam','snow')])
    deck = np.vstack([m.vertices for r,m in meshes if r=='tread'])
    assert 12+deck[:,1].min()>roof[:,1].max()
