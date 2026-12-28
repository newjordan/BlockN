import numpy as np
from core.architecture import ise
from core.architecture.timber_monuments import builder


def test_splayed_chairs():
    parts = list(ise.ridge_frame())
    beam = parts[-1][1]
    def seated():
        y,z = beam.vertices[:,1:].T
        chairs = [m for r,m in parts if r=='fork']
        if len(chairs)!=2 or not np.isclose(y.min(),14):
            return False
        for m in chairs:
            for _,h,d in m.vertices:
                if h>=14 and abs(d)<.5:
                    if not np.isclose(abs(d-z.mean()),np.interp(h,[y.min(),y.max()],
                                                       [np.ptp(z[y==v])/2 for v in (y.min(),y.max())])):
                        return False
        return True
    assert seated()
    beam.apply_translation([0,0,.04])
    assert not seated()
    beam.apply_translation([0,0,-.04])
    assert seated()
    parts.pop(1)
    assert not seated()


def test_guard_bearings():
    parts = [(r,m.bounds.copy()) for r,m in ise.granary()]
    def supported():
        return all(any(r=='guard' and np.allclose(g.mean(0)[::2],leg.mean(0)[::2])
                       and np.isclose(g[0,1],leg[1,1]) and any(k=='summer' and np.isclose(b[0,1],g[1,1])
                       and np.isclose(b.mean(0)[0],g.mean(0)[0]) for k,b in parts)
                       for r,g in parts) for role,leg in parts if role=='leg')
    assert supported()
    parts.pop(1)
    assert not supported()


def test_gate_axes():
    parts = [(r,m.bounds.copy()) for r,m in builder('ise')()]
    assert sum(r=='guard' for r,b in parts)==24
    assert sum(r=='pale' for r,b in parts)==4620
    def clear():
        return all(not (np.all(b[0]<[x+1.8,3,-12]) and np.all(b[1]>[x-1.8,0,-25]))
                   for _,b in parts for x in (-27,27))
    assert clear()
    parts.append(('fallen',np.array([[24,0,-21],[30,1,-20]])))
    assert not clear()
