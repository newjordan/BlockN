from collections import Counter
import numpy as np
import pytest
from core.architecture import karakuri, timber_monuments


def inspect(parts):
    stock = {}
    for role,m in parts:
        assert m.is_volume
        stock.setdefault(role,[]).append(m)
    assert len(stock.get('drawkey',[]))==1
    key, = stock['drawkey']
    sole, = stock['sole']
    cam, = stock['cam']
    assert np.isclose(cam.bounds[1,1],sole.bounds[0,1])
    for m in stock['pushrod']+stock['clevis']:
        assert np.isclose(m.bounds[0,1],sole.bounds[1,1])
        for z in m.bounds[:,2]:
            assert key.bounds[0,2]<z<key.bounds[1,2]
            for x in key.bounds[:,0]:
                for y in key.bounds[:,1]:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-7
    p = stock['roller'][0].bounds.mean(0)
    assert np.isclose(p[1]-sole.bounds[0,1],3.42)
    axis = p[:2]-[-.9,5]
    normal = np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
    for rail in stock['sleeve']:
        d = (rail.vertices[:,:2]-p[:2])@normal
        assert np.isclose(min(abs(d)),.09) and d.min()*d.max()>0


@pytest.mark.parametrize('phase',np.arange(12)*np.pi/6)
def test_cycle(phase):
    inspect(karakuri.follower(phase))


@pytest.mark.parametrize('damage',['missing','drawkey','cam','roller','sleeve'])
def test_fault(damage):
    parts = list(karakuri.follower(.76))
    if damage=='missing':
        parts = [(r,m) for r,m in parts if r!='drawkey']
    else:
        dict(parts)[damage].apply_translation([0,0,.6] if damage=='drawkey' else [0,.3,0])
    with pytest.raises(AssertionError):
        inspect(parts)


def test_gate():
    c = Counter(r for r,m in timber_monuments.builder('karakuri')())
    assert c['cam']==c['drawkey']==14 and c['fan']==154 and c['mask']==7
    assert c['root']==2 and sum(c.values())>10000
