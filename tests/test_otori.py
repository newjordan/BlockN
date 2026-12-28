import numpy as np
from core.architecture.otori import crossbar, trunk
from core.architecture.timber_monuments import builder


def test_tapered_keys():
    stock = list(crossbar())
    def fit():
        keys = [m for k,m in stock if k=='key']
        tips = [m for k,m in stock if k=='tip']
        if len(keys)!=2 or len(tips)!=2:
            return False
        for side,key,tip in zip((-1,1),keys,tips):
            if not np.allclose(key.bounds[:,2],[-.2,.2]):
                return False
            outer = key.vertices[side*key.vertices[:,0]>11.7]
            inner = tip.vertices[side*tip.vertices[:,0]<13]
            if len(outer)!=4 or len(inner)!=4:
                return False
            edge = outer[np.argsort(outer[:,1])][::2]
            if not np.allclose(np.interp(inner[:,1],edge[:,1],edge[:,0]),inner[:,0]):
                return False
        return True
    assert fit()
    stock[-1][1].apply_translation([.05,0,0])
    assert not fit()
    stock.pop()
    assert not fit()


def test_staves():
    rings = [m for k,m in trunk() if k=='stave']
    def closed():
        return len(rings)==48 and all(np.isclose(sum(m.volume for m in rings[i:i+16]),
            8*np.sin(np.pi/8)*(1.44**2-1)*h) for i,h in [(0,10),(16,5),(32,2.5)])
    assert closed()
    rings.pop(12)
    assert not closed()


def test_road():
    stock = [(k,m.bounds) for k,m in builder('otori')()]
    assert len(stock)>10000 and sum(k=='light' for k,b in stock)==102
    assert sum(k=='ballast' for k,b in stock)==840
    def clear():
        return not any(np.all(lo<[2,3,44]) and np.all(hi>[-2,.001,-62]) for k,(lo,hi) in stock)
    assert clear()
    stock.append(('fallen',np.array([[-3,1,0],[3,1.2,.2]])))
    assert not clear()
