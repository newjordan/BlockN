import numpy as np
from core.architecture.shukubo import portal, flight
from core.architecture.timber_monuments import builder


def test_mortise_and_retention():
    parts = list(portal(8))
    def locked():
        keys = [m.bounds for r,m in parts if r=='kusabi']
        webs = [m.bounds for r,m in parts if r=='heart']
        eyes = [m.bounds for r,m in parts if r=='bow' and m.bounds[0,1]>5]
        return len(keys)==2 and all(
            np.allclose(k[:,1],[a[1,1],eye[0,1]]) and
            k[0,2]<a[1,2]<b[0,2]<k[1,2] and
            np.allclose(eye[:,2],[a[1,2],b[0,2]])
            for k,a,b,eye in zip(keys,webs,webs[1:],eyes))
    assert locked()
    key = next(p for p in parts if p[0]=='kusabi')
    parts.remove(key)
    assert not locked()
    key[1].apply_translation([0,.05,0])
    parts.insert(0,key)
    assert not locked()


def test_chain_continuity():
    parts = list(builder('shukubo')())
    assert sum(r=='tread' for r,m in parts)==120
    assert sum(r=='ridge' for r,m in parts)==2
    bows = [m for r,m in parts if r=='bow']
    beams = [m for r,m in parts if r=='bearer']
    def hanging():
        if len(bows)!=324 or len(beams)!=9:
            return False
        for i in range(18):
            rings = [m.bounds for m in bows[i*18:i*18+18]]
            if not np.isclose(rings[0][1,1],beams[i//2].bounds[0,1]):
                return False
            for a,b in zip(rings[1::2],rings[2::2]):
                if not np.isclose(a[0,1],b[1,1]) or not np.allclose(a.mean(0)[::2],b.mean(0)[::2]):
                    return False
        return True
    assert hanging()
    bows[110].apply_translation([.4,0,0])
    assert not hanging()


def test_inclined_seats():
    parts = list(flight())
    beam = next(m for r,m in parts if r=='stringer')
    def seated():
        def offset(m):
            return m.vertices[:,1]-.625*m.vertices[:,0]
        return all(np.isclose(offset(beam).max(),offset(m).min()) for r,m in parts if r=='tread')
    assert seated()
    beam.apply_translation([0,-.1,0])
    assert not seated()
