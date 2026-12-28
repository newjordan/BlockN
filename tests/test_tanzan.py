import numpy as np
from core.architecture.tanzan import crown, CORNERS
from core.architecture.timber_monuments import builder


def test_stepped_seats():
    stock = list(crown(5,0))
    def seated():
        if len(stock)!=6:
            return False
        for j,x in enumerate(CORNERS):
            for i,z in enumerate(CORNERS):
                for side,h in enumerate((.22,.38)):
                    base,leaf = stock[i*3][1],stock[j*3+1+side][1]
                    for u in (x+.3*(side-1),x+.3*side):
                        for v in (z-.3,z+.3):
                            if not all(np.any(np.all(np.isclose(m.vertices,[u,h,v]),axis=1))
                                       for m in (base,leaf)):
                                return False
        return True
    assert seated()
    assert np.isclose(sum(m.volume for _,m in stock),4*10*.36-4*.6**3)
    stock[2][1].apply_translation([0,.16,0])
    assert not seated()
    stock.pop(2)
    assert not seated()


def test_stage_bearings():
    parts = [(k,m.bounds.copy()) for k,m in builder('tanzan')()]
    assert len(parts)>20000 and sum(k=='bell' for k,b in parts)==52
    posts = [b for k,b in parts if k=='shaft']
    beams = [b for k,b in parts if k=='lower']
    def carried():
        return len(posts)==52 and all(any(np.isclose(lo[1],p[1,1]) and
            np.all(lo[::2]<=p[0,::2]) and np.all(hi[::2]>=p[1,::2])
            for lo,hi in beams) for p in posts)
    assert carried()
    posts[13][1,1] -= .2
    assert not carried()


def test_mast_well():
    frames = [m.bounds.copy() for k,m in crown(3,8)]
    def clear():
        return all(np.any((lo[::2]>=.53)|(hi[::2]<=-.53)) for lo,hi in frames)
    assert clear()
    frames[0][:,2] += 1.6
    assert not clear()
