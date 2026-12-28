import numpy as np
import pytest

from core.architecture.phoenix import members


@pytest.fixture(scope='module')
def parts():
    stock = {}
    for role,m in members():
        stock.setdefault(role,[]).append(m.bounds)
    return {k:np.array(v) for k,v in stock.items()}


def test_bearings(parts):
    for top,base,n in [('walk','sleeper',4),('sleeper','groundcap',2),('groundcap','shoe',2),
                       ('crosshead','hashira',2),('headplate','hijiki',4),('hammer','headplate',4),
                       ('crownpost','hammer',1),('spine','shortking',5),('shortking','nuki',1)]:
        def sound(stock):
            a,b = stock.transpose(1,0,2)
            for lo,hi in parts[top]:
                lap = np.minimum(b,hi)-np.maximum(a,lo)
                if ((abs(lo[1]-b[:,1])<1e-6)&(lap[:,::2]>.01).all(1)).sum()<n:
                    return False
            return True
        base_stock = parts[base]
        if top=='sleeper':
            base_stock = np.concatenate([base_stock,parts['crosshead']])
        assert sound(base_stock),top
        assert not sound(base_stock[base_stock[:,1,0]<37]),base


def test_three_passages_and_turns(parts):
    bounds = np.concatenate(list(parts.values()))
    def clear(stock):
        a,b = stock.transpose(1,0,2)
        for x,z,u,v in [(-41.5,-.9,-1.3,.9),(1.3,-.9,41.5,.9),
                        (2.2,0,3.8,6.9),(-3.8,0,-2.2,6.9),
                        (-3.8,5.1,3.8,6.9),(-.9,5.1,.9,33.6),
                        (39.7,-20,41.5,0),(-41.5,-20,-39.7,0)]:
            if (np.minimum(b,[u,3.1,v])-np.maximum(a,[x,.9,z])>1e-6).all(1).any():
                return False
        return True
    assert clear(bounds)
    for x,z in [(10,0),(-10,0),(0,7.5),(40,-9),(-40,-9)]:
        assert not clear(np.vstack([bounds,[[[x,1,z],[x+.5,2,z+.5]]]]))


def test_both_walk_levels(parts):
    def area(stock,y):
        boards = stock[np.isclose(stock[:,1,1],y)]
        return np.prod((boards[:,1]-boards[:,0])[:,::2],axis=1).sum()
    for y,expected in [(.9,544),(4.9,448)]:
        stock = parts['walk']
        assert area(stock,y)==pytest.approx(expected)
        assert area(stock[stock[:,0,2]>-19],y)<expected
    assert len(parts['jewel'])==14
    assert len(parts['bird'])==42
