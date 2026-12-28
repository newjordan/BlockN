import numpy as np
from core.architecture import izumo
from core.architecture.timber_monuments import builder


def test_bearing_chain():
    assert builder('izumo') is izumo.members
    stock = list(izumo.bundle(0,0))
    def seated(parts):
        foot, *logs, head = [m.bounds for r,m in parts if r!='hoop']
        return len(logs)==3 and all(np.allclose(b[:,1],[foot[1,1],head[0,1]]) and
                                    np.all(b[0,::2]>=head[0,::2]) and
                                    np.all(b[1,::2]<=head[1,::2]) for b in logs)
    assert seated(stock) and not seated(stock[:1]+stock[2:])
    stock[-1][1].apply_translation([0,.15,0])
    assert not seated(stock)


def test_closed_bands():
    parts = [m for r,m in izumo.bundle(0,0) if r=='hoop']
    def closed(ring):
        return all(np.allclose(a.vertices[:4],b.vertices[4:]) for a,b in zip(ring,ring[1:]+ring[:1]))
    assert len(parts)==120 and all(closed(parts[i:i+24]) for i in range(0,120,24))
    assert not closed(parts[1:24])


def test_carriage_contact():
    parts = list(izumo.approach())
    steps = [m for r,m in parts if r=='tread']
    beams = [m.bounds for r,m in parts if r=='string']
    def carried(stock):
        for m in steps:
            x,y,z = m.vertices.T
            if not np.allclose(y[y<y.max()],(z[y<y.max()]+71.6)*5/12-.22):
                return False
            if sum(b[0,2]<z.mean()<b[1,2] and np.isclose(b[1,1],(b[1,2]+71.6)*5/12-.22)
                   for b in stock)!=3:
                return False
        return True
    assert len(steps)==120 and carried(beams) and not carried(beams[1:])
    steps[-1].apply_translation([0,.1,0])
    assert not carried(beams)


def test_procession_clearance():
    gate = [m.bounds for _,m in izumo.rope()]
    def clear(stock):
        return all(b[1,0]<2 or b[0,0]>7 or b[0,1]>(b[1,2]+71.6)*5/12+2.3 for b in stock)
    assert clear(gate)
    assert not clear(gate+[gate[-37]-[0,2,0]])
