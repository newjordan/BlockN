from collections import Counter
import numpy as np
import pytest
from core.architecture import takijo
from core.architecture.timber_monuments import builder


def fitted(parts):
    cap,neck,pin,post,tusk,key = parts
    def through(socket,stock,axes):
        return socket.euler_number==0 and all(
            np.isclose(socket.vertices[:,axes],v).all(1).any()
            for v in stock.bounding_box.vertices[:,axes])
    return (through(cap,neck,[0,2]) and through(neck,pin,[0,1]) and
            through(post,tusk,[1,2]) and through(tusk,key,[0,1]) and
            np.isclose(post.bounds[1,1],cap.bounds[0,1]) and
            np.isclose(cap.bounds[1,1],pin.bounds[0,1]) and
            np.isclose(post.bounds[1,0],key.bounds[0,0]))


@pytest.mark.parametrize('i',range(6))
def test_damage(i):
    parts = [m for _,m in takijo.pendant()]
    assert fitted(parts)
    parts[i].apply_translation([.07,.07,.07])
    assert not fitted(parts)


def test_flights():
    stock = list(takijo.stair())
    for side in (-1,1):
        steps = [m.bounds for r,m in stock if r=='step' and side*m.centroid[0]>0]
        assert len(steps)==144
        assert np.allclose(np.diff([0]+[b[1,1] for b in steps]),np.tile([0]*12+[1/6]*36,3))
        assert np.allclose([b[1,2] for b in steps[:-1]],[b[0,2] for b in steps[1:]])
    beams = [m.bounds for r,m in stock if r=='beam']
    rails = [m for r,m in stock if r=='stringer']
    for i,m in enumerate(rails):
        assert np.allclose(m.bounds[:,1]-[0,.32],[b[1,1] for b in beams[i//6:i//6+2]])


def test_castle():
    c = Counter(r for r,m in builder('takijo')())
    assert c['pendant']==c['cotter']==c['pin']==26
    assert c['step']==288 and c['baluster']==576 and c['shinbashira']==4
    assert c['stream']+c['rapid']==2336 and c.total()>30000
