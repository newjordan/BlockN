from collections import Counter
import numpy as np
import pytest
from core.architecture import sandan, timber_monuments


def check(parts):
    rails,stiles = parts[:7],parts[7:24]
    for i,rail in enumerate(rails):
        assert np.isclose(rail.volume,(8.8*.32-17*.24*.16)*.24)
        for j,stile in enumerate(stiles):
            # Four common notch roots per crossing, on the lap plane.
            for dx in (-.12,.12):
                for dy in (-.12,.12):
                    corner = [j*.5-4+dx,i*.6+.45+dy,0]
                    for m in (rail,stile):
                        assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-7
    for s,(shaft,spike) in zip((-1,1),(parts[40:42],parts[42:44])):
        assert np.isclose(shaft.volume,1.3*.48**2-.24**2*.48)
        for v in spike.vertices-[0,10,.832]:
            root = np.clip(v,-.24,.24)
            root[0] = v[0]
            assert np.linalg.norm(shaft.vertices-root-[0,10,.832],axis=1).min()<1e-7
        assert np.isclose(shaft.bounds.mean(0)[0],s*.65)


@pytest.mark.parametrize('index',[0,6,7,15,23,40,41,42,43])
def test_damage(index):
    parts = [m for _,m in sandan.mechanism(0)]
    check(parts)
    parts[index].apply_translation([.01,0,0])
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('lift',[0,.4,1.5,2.1,3.6,4.4])
def test_travel(lift):
    parts = list(sandan.mechanism(lift))
    for role,m in parts:
        assert m.is_volume
        if role=='haul':
            assert np.allclose(m.bounds[:,1],[lift+4.5,10])
        if role=='stile':
            assert np.isclose(m.bounds[1,1],lift+4.5)
            assert np.isclose((m.vertices[:,1]-.2*m.vertices[:,2]).min(),lift)
        if role in ('rail','stile'):
            assert abs(m.vertices[:,2]).max()<.18 and abs(m.vertices[:,0]).max()<4.42
            assert m.bounds[1,1]<9.3


def test_castle():
    counts = Counter(r for r,m in timber_monuments.builder('sandan')())
    assert counts['stile']==51 and counts['rail']==21
    assert counts['barrel']==counts['handspike']==counts['shinbashira']==6
    assert counts['anchor']==18 and counts['curb']==160 and sum(counts.values())>35000
