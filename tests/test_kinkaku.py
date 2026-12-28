import numpy as np
from core.architecture import kinkaku
from core.architecture.timber_monuments import builder


def test_five_housings():
    assert builder('kinkaku') is kinkaku.members
    stock = list(kinkaku.fishing_stage())
    ribs = [m for r,m in stock if r=='cantilever']
    beams = [m.bounds for r,m in stock if r=='bolster']

    def seated():
        for rib in ribs:
            x,y,z = rib.vertices.T
            cheeks = sorted(z[(y==1.4)&(x==x.min())])
            if not np.allclose(cheeks,np.ravel([b[:,2] for b in beams])):
                return False
        return True
    assert len(ribs)==13 and seated()
    ribs[3].apply_translation([0,0,.08])
    assert not seated()


def test_pile_bents():
    parts = list(kinkaku.fishing_stage())
    pads = [m.bounds for r,m in parts if r=='ishi']
    posts = [m.bounds for r,m in parts if r=='pile']
    beams = [m.bounds for r,m in parts if r=='bolster']

    def carried():
        return all(any(np.allclose(p.mean(0)[::2],b.mean(0)[::2]) and p[0,1]==b[1,1]
                       and any(a[0,1]==p[1,1] and a[0,2]<p.mean(0)[2]<a[1,2] for a in beams)
                       for p in posts) for b in pads)
    assert len(pads)==25 and carried()
    posts.pop(2)
    assert not carried()


def test_fishing_floor():
    parts = list(kinkaku.fishing_stage())
    tips = [m.bounds for r,m in parts if r=='cantilever']
    boards = [m.bounds for r,m in parts if r=='board' and m.bounds[0,2]<-9]

    def covered():
        return all(b[0,2]==a[1,2] for a,b in zip(boards,boards[1:])) and all(
            b[0,1]==t[1,1] and t[0,2]<=b[0,2] and b[0,0]<t[0,0]<t[1,0]<b[1,0]
            for b in boards for t in tips)
    assert len(boards)==20 and covered()
    boards.pop(8)
    assert not covered()
