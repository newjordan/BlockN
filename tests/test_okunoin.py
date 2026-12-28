import numpy as np
from core.architecture.okunoin import crown, bridge, block
from core.architecture.timber_monuments import builder


def test_crown_fit():
    parts = list(crown())
    def closed():
        # Every internal face vertex on each bevel follows the same setting-out.
        for role,m in parts:
            x,y,z = m.vertices.T
            if role=='pin':
                if not np.allclose(m.bounds,[[-.49,2.29,-.11],[.49,2.51,.11]]):
                    return False
            elif not np.all(np.isclose(abs(z),.25+.25*(y-2)) |
                            np.isclose(abs(z),1 if role=='jaw' else .11)):
                return False
        return np.isclose(sum(m.volume for k,m in parts),2*.52*.8+.46*.22**2)
    assert closed()
    parts[3][1].apply_translation([0,.03,0])
    assert not closed()
    parts.pop(3)
    assert not closed()


def test_walk():
    decks = [m.vertices.copy() for k,m in bridge() if k=='deck']
    def continuous():
        return len(decks)==96 and all(np.allclose(a[a[:,2]==a[:,2].max()],b[b[:,2]==b[:,2].min()])
            for a,b in zip(decks,decks[1:]))
    assert continuous()
    decks[52][:,1] += .05
    assert not continuous()


def test_lantern_aisle():
    parts = [(k,m.bounds) for k,m in builder('okunoin')()]
    assert len(parts)>20000
    assert sum(k=='eye' for k,b in parts)==2
    hooks = [b for k,b in parts if k=='hook']
    racks = [b for k,b in parts if k=='rack']
    def hung():
        return len(hooks)==160 and all(any(abs(a[1]-.06-d[1])<1e-6 and
            c[0]>b[0] and d[0]<a[0] and c[2]<b[2]<d[2] for c,d in racks) for b,a in hooks)
    assert hung()
    racks.pop()
    assert not hung()
    def clear():
        return not any(np.all(a<[.85,3.4,36.9]) and np.all(b>[-.85,1.29,26]) for k,(a,b) in parts)
    assert clear()
    parts.append(('jam',block(-1,1,2,3,29,30).bounds))
    assert not clear()
