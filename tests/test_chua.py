import numpy as np
from core.architecture.chua import hanger, truss
from core.architecture.timber_monuments import builder


def test_cotter():
    parts = list(hanger())
    def seated():
        keys = [m for k,m in parts if k=='cotter']
        if len(keys)!=1:
            return False
        m = keys[0]
        foot = next(m for k,m in parts if k=='foot')
        v = m.vertices[m.vertices[:,1]<-1]
        f = foot.vertices[foot.vertices[:,1]>-1.4]
        return (np.allclose(m.bounds[:,0],[-.18,.18]) and np.isclose(m.bounds[1,1],-.8)
                and np.allclose(np.polyfit(v[:,2],v[:,1],1),np.polyfit(f[:,2],f[:,1],1)))
    assert seated()
    parts[-1][1].apply_translation([0,0,.1])
    assert not seated()
    parts.pop()
    assert not seated()


def test_web():
    posts = [m for k,m in truss() if k=='web']
    def bearing():
        return len(posts)==18 and all(np.isclose(m.bounds[0,1],0) and
            np.allclose(m.vertices[:,1],np.where(m.vertices[:,1]>0,
                .44*(10-abs(m.vertices[:,0])),0)) for m in posts)
    assert bearing()
    posts[0].apply_translation([0,.1,0])
    assert not bearing()
    posts.pop()
    assert not bearing()


def test_crossing():
    stock = [(k,m.bounds) for k,m in builder('chua')()]
    assert len(stock)>10000 and sum(k=='cotter' for k,b in stock)==10
    assert sum(k=='counter' for k,b in stock)==40
    def clear():
        return not any(np.all(lo<[50,2.6,1.2]) and np.all(hi>[-50,.001,-1.2]) for k,(lo,hi) in stock)
    assert clear()
    stock.append(('fallen',np.array([[7,1,-4],[8,1.3,4]])))
    assert not clear()
