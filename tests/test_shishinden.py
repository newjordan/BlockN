import numpy as np
import pytest
from core.architecture.shishinden import balustrade
from core.architecture.timber_monuments import builder


def test_raking_mortises():
    parts = list(balustrade())
    def fit():
        # Undo the rake before checking contact planes at all twenty stations.
        def bounds(role):
            boxes = []
            for r,m in parts:
                if r==role:
                    v = m.vertices.copy()
                    v[:,1] -= .36*v[:,2]
                    boxes.append([v.min(0),v.max(0)])
            return np.array(boxes)
        rails = bounds('runner')
        if len(rails)!=2:
            return False
        sides = bounds('stile').reshape(20,2,2,3)
        web = bounds('web').reshape(20,2,2,3)
        return (np.allclose(rails[:,0,0],sides[:,0,1,0,None]) and
                np.allclose(rails[:,1,0],sides[:,1,0,0,None]) and
                np.allclose(rails[:,1,1],web[:,:,0,1]) and
                np.allclose(rails[0,0,1],bounds('heel')[:,1,1]) and
                np.allclose(rails[1,0,1],web[:,0,1,1]))
    assert fit()
    parts[1][1].apply_translation([0,0,.12])
    assert not fit()
    parts.pop(1)
    assert not fit()


@pytest.fixture(scope='module')
def court():
    stock = {r:[] for r in 'heel flight cord drop yoke summer pier'.split()}
    for r,m in builder('shishinden')():
        if r in stock:
            stock[r].append(m.bounds.copy())
    return {r:np.array(v) for r,v in stock.items()}


def test_stair_bearings(court):
    heels = court['heel'].reshape(4,20,2,3).copy()
    steps = court['flight']
    def seated():
        return (np.allclose(heels[:,:,0,1],steps[:,1,1]) and
                np.allclose(heels.mean(2)[:,:,2],steps.mean(1)[:,2]))
    assert len(court['pier'])==119 and seated()
    heels[2,9,:,1] += .05
    assert not seated()


def test_suspension(court):
    cords = court['cord'].copy()
    def connected():
        for cord in cords:
            x,z = cord.mean(0)[::2]
            def contact(role,end,y):
                return any(a[0]<x<b[0] and a[2]<z<b[2] and np.isclose((a,b)[end][1],y)
                           for a,b in court[role])
            if not (contact('yoke',1,cord[0,1]) and contact('drop',0,cord[1,1]) and
                    contact('summer',0,court['drop'][0,1,1])):
                return False
        return True
    assert len(cords)==8 and connected()
    cords[-1,:,0] += .3
    assert not connected()
