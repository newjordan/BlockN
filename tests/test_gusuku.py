import numpy as np
from core.architecture import gusuku
from core.architecture.timber_monuments import builder


def test_scarf_socket():
    stock = dict(gusuku.crest())
    def seated():
        if 'draw' not in stock:
            return False
        for s,r in [(-1,'scarf'),(1,'hook')]:
            for p in [(s*.09,.32),(s*.14,.52)]:
                for role in (r,'draw'):
                    if not np.any(np.all(np.isclose(stock[role].vertices[:,:2],p),axis=1)):
                        return False
        return True
    assert seated()
    stock['draw'].apply_translation([.08,0,0])
    assert not seated()
    del stock['draw']
    assert not seated()


def test_gallery():
    parts = [(r,m.bounds.copy()) for r,m in gusuku.ascent()]
    stairs = [b for r,b in parts if r=='step']
    def climbs():
        return len(stairs)==48 and all(np.isclose(b[1,1],3+.1875*(i+1)) and
            np.allclose(b[:,2],[6+i*.5,6.5+i*.5]) for i,b in enumerate(stairs))
    assert climbs()
    stairs[9][:,1] -= .3
    assert not climbs()
    stairs.pop(9)
    assert not climbs()


def test_seaway():
    parts = [(r,m.bounds.copy()) for r,m in builder('gusuku')()]
    assert len(parts)>25000
    assert sum(r=='draw' for r,_ in parts)==2
    assert sum(r=='step' for r,_ in parts)==96
    def clear():
        return not any(np.all(a<[4,8,29]) and np.all(b>[-4,.01,-20]) for _,(a,b) in parts)
    assert clear()
    next(b for r,b in parts if r=='beam' and b[0,1]==9.1)[:,1] -= 2
    assert not clear()
