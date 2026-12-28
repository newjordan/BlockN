import numpy as np
from core.architecture import nandaimon as gate
from core.architecture.timber_monuments import builder


def test_tunnels():
    assert builder('nandaimon') is gate.members
    parts = list(gate.skeleton())
    posts = [m for r,m in parts if r=='hashira']
    arms = [m for r,m in parts if r=='sashihijiki']
    assert len(posts)==18 and all(m.is_volume and m.euler_number==2-2*16 for m in posts)

    def fitted():
        for p in posts:
            x = p.bounds[:,0].mean()
            through = [a for a in arms if abs(a.bounds[:,0].mean()-x)<.5]
            if len(through)!=12:
                return False
            for a in through:
                for u in a.bounds[:,0]:
                    for y in a.bounds[:,1]:
                        for z in p.bounds[:,2]:
                            if not np.any(np.linalg.norm(p.vertices-[u,y,z],axis=1)<1e-7):
                                return False
        return True
    assert fitted()
    arms[3].apply_translation([.04,0,0])
    assert not fitted()
    arms.pop(3)
    assert not fitted()


def test_bracket_stack():
    parts = list(gate.skeleton())
    seats = [m.bounds for r,m in parts if r=='masu']
    arms = [m.bounds for r,m in parts if r=='sashihijiki']
    def supported():
        return all(sum(abs(a[1,1]-b[0,1])<1e-6 and a[0,0]>b[0,0] and a[1,0]<b[1,0]
                       and a[0,2]<=b[0,2]<b[1,2]<=a[1,2] for b in seats)==2*(i%6+1)
                   for i,a in enumerate(arms))
    assert len(arms)==72 and supported()
    seats.pop()
    assert not supported()


def test_guardian_screen():
    parts = list(gate.guardian(10,1))
    bars = [m.bounds for r,m in parts if r=='bar' and m.bounds[0,2]<-5]
    def closed():
        centers = sorted(b[:,0].mean() for b in bars)
        return max(np.diff(centers))<.3 and all(np.allclose(b[:,1],[.3,6.1]) for b in bars)
    assert len(bars)==15 and closed()
    bars.pop(7)
    assert not closed()
