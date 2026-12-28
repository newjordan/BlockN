from collections import Counter
import numpy as np
import pytest
from core.architecture import ikane, timber_monuments


def check(parts,n):
    beam,rod,key,*pack = parts
    assert all(m.is_volume for m in parts)
    assert np.isclose(beam.volume,(36-.8**2)*1.6)
    for x in (-.4,.4):
        for z in (-.4,.4):
            for y in (24,25.6):
                assert np.linalg.norm(beam.vertices-[x,y,z],axis=1).min()<1e-8
    assert np.allclose(rod.bounds[:,[0,2]],[[-.4,-.4],[.4,.4]])
    assert np.isclose(rod.bounds[0,1],21.4+.2*n)
    for x,y,z in key.vertices:
        assert np.linalg.norm(rod.vertices-[x,y,np.sign(z)*.4],axis=1).min()<1e-8
    assert np.allclose(key.bounds[:,2],[-1.6,1.6])
    assert len(pack)==2*n
    for side in range(2):
        y = beam.bounds[1,1]
        for m in pack[side*n:(side+1)*n]:
            assert np.allclose(m.bounds[0],[-.34,y,(-.98,.4)[side]])
            y = m.bounds[1,1]
        assert np.isclose(y,key.bounds[0,1])


@pytest.mark.parametrize('i',range(9))
def test_damage(i):
    parts = [m for _,m in ikane.yoke(3)]
    check(parts,3)
    parts[i].apply_translation([.02,0,0])
    with pytest.raises(AssertionError):
        check(parts,3)


@pytest.mark.parametrize('n',range(7))
def test_lift(n):
    check([m for _,m in ikane.yoke(n)],n)
    stock = list(ikane.suspension(n))
    cap = dict(stock)['capstone']
    assert np.isclose(dict(stock)['bronze'].bounds[1,1],cap.bounds[0,1])
    for role,m in stock:
        if role=='yoke':
            assert m.is_volume and np.isclose(m.volume,(52-2*.8**2)*1.6)
        if role=='pendant':
            assert np.isclose(m.bounds[0,1],cap.bounds[1,1])


def test_sanctuary():
    counts = Counter(r for r,m in timber_monuments.builder('ikane')())
    assert counts['roller']==128 and counts['lag']==512 and counts['brace']==60
    assert counts['yoke']==2 and counts['pendant']==4 and counts['packer']==24
    assert counts['stud']==108 and sum(counts.values())>20000
