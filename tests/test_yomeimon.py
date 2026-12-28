import numpy as np
from core.architecture import timber_monuments as index
from core.architecture.yomeimon import approach, block, gate, crown, AXES


def test_registry():
    for key in (*index.STREAMS,*index.DOCUMENTS):
        assert callable(index.builder(key))
    assert next(index.builder('yomeimon')())[0]=='approach'


def test_processional_way():
    stairs = [m.bounds for r,m in approach() if r=='approach']
    def continuous():
        lo,hi = np.array(stairs).transpose(1,0,2)
        return (np.allclose(np.diff(np.r_[-4.8,hi[:,1]]),.2) and
                np.allclose(hi[:-1,2],lo[1:,2]) and np.isclose(hi[-1,1],0))
    assert continuous()
    stairs.pop(12)
    assert not continuous()
    stock = [m.bounds for _,m in gate()]
    def clear():
        return not any(a[0]<1.65 and b[0]>-1.65 and b[1]>0 and a[1]<5 for a,b in stock)
    assert clear()
    stock.append(block(-3,3,2,3,-5,-4).bounds)
    assert not clear()


def test_three_throws():
    arms = [m.bounds for r,m in gate() if r=='hijiki']
    def supported():
        for x in AXES:
            for s in (-1,1):
                for head in (7,16):
                    for i in (1,2,3):
                        z = s*(5+.6*i)
                        if not any(a[0]<x<b[0] and a[2]<z<b[2] and
                                   np.isclose(b[1],head+i*.6) for a,b in arms):
                            return False
        return True
    assert supported()
    arms.pop(5)
    assert not supported()


def test_cusped_barge_bearings():
    stock = list(crown())
    shoes = [m.bounds for r,m in stock if r=='outrigger']
    panels = [m.bounds for r,m in stock if r=='gable']
    def seated():
        return all(any(np.isclose(b[1],c[1]) and a[2]<=c[2]<b[2] and
                       a[0]<x<b[0] and c[0]<x<d[0]
                       for a,b in shoes for c,d in panels) for x in (-2.5,2.5))
    assert seated()
    shoes.pop()
    assert not seated()
