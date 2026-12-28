import numpy as np
from core.architecture import shosoin
from core.architecture.timber_monuments import builder


def test_lock():
    logs = [m for _,m in shosoin.vault(0)]
    assert len(logs)==96
    # At the front left crossing the lap faces must coincide on all four corners.
    def seated():
        return len(logs)==96 and all(any(np.allclose(p,[x,5.16,z]) for p in m.vertices)
            for m in (logs[0],logs[24]) for x in (-5.8,-5.4) for z in (-5.8,-5.4))
    assert seated()
    logs[24].apply_translation([0,.03,0])
    assert not seated()
    logs[24].apply_translation([0,-.03,0])
    assert seated()
    logs.pop(24)
    assert not seated()


def test_hatch():
    parts = [m.bounds.copy() for _,m in shosoin.platform(True)]
    def clear():
        return not any(np.all(a<[.88,5,.88]) and np.all(b>[-.88,0,-.88]) for a,b in parts)
    assert clear()
    covers = [m.bounds for r,m in shosoin.platform(False) if r=='hatch']
    assert len(covers)==10
    parts.extend(covers)
    assert not clear()


def test_treasury():
    parts = [(r,m.bounds.copy()) for r,m in builder('shosoin')()]
    assert len(parts)>15000 and sum(r=='chest' for r,_ in parts)==480
    assert sum(r=='saddle' for r,_ in parts)>40
    posts = [b for r,b in parts if r=='stilt']
    pads = [b for r,b in parts if r=='ishi']
    def bearing():
        return len(posts)==len(pads)==60 and all(np.isclose(p[0,1],b[1,1]) and
            np.allclose(p.mean(0)[::2],b.mean(0)[::2]) for p,b in zip(posts,pads))
    assert bearing()
    posts[11][:,1] += .1
    assert not bearing()
