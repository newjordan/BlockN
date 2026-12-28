from collections import Counter
import numpy as np
import pytest
from core.architecture import bianzhong, timber_monuments


def inspect(parts):
    stock = {}
    for role,m in parts:
        assert m.is_volume
        stock.setdefault(role,[]).append(m)
    assert len(stock.get('dog',[])) == 2
    beam, = stock['carrier']
    for i,key in enumerate(stock['dog']):
        lo,hi = key.bounds
        for m in [beam,*stock['fork'][2*i:2*i+2]]:
            for x in (lo[0],hi[0]):
                for y in (lo[1],hi[1]):
                    for z in m.bounds[:,2]:
                        assert lo[2]<z<hi[2]
                        assert np.min(np.linalg.norm(m.vertices-[x,y,z],axis=1))<1e-7
        assert np.isclose(stock['post'][i].bounds[1,1],beam.bounds[0,1])
    for i,bell in enumerate(stock['bronze']):
        chain = [bell,stock['neck'][i],stock['yoke'][i]]
        for strap in stock['strap'][2*i:2*i+2]:
            for a,b in zip(chain+[strap],chain[1:]+[strap,stock['capstrap'][i]]):
                assert np.isclose(a.bounds[1,1],b.bounds[0,1])
                assert (np.minimum(a.bounds[1,::2],b.bounds[1,::2]) >
                        np.maximum(a.bounds[0,::2],b.bounds[0,::2])).all()
        assert np.isclose(stock['capstrap'][i].bounds[0,1],beam.bounds[1,1])


@pytest.mark.parametrize('damage',[None,'missing','dog','carrier','bronze','strap'])
def test_rank(damage):
    parts = list(bianzhong.rank())
    if not damage:
        inspect(parts)
        return
    i = next(i for i,(role,m) in enumerate(parts) if role==('dog' if damage=='missing' else damage))
    if damage=='missing':
        parts.pop(i)
    else:
        parts[i][1].apply_translation([0,0,.56])
    with pytest.raises(AssertionError):
        inspect(parts)


def test_terraces():
    count = Counter(r for r,m in timber_monuments.builder('bianzhong')())
    assert count['bronze']==162 and count['dragon']==36 and count['shell']==9
    assert count['dou']==324 and count['tread']==225 and sum(count.values())>40000
