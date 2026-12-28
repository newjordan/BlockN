from collections import Counter
import numpy as np
import pytest
from core.architecture import honmaru
from core.architecture.timber_monuments import builder


def test_mitres():
    assert builder('honmaru') is honmaru.members
    stock = [m for r,m in honmaru.cove() if r in ('band','gold','cove')]
    def joined():
        corners = Counter(tuple(p) for m in stock for p in m.vertices.round(6)
                          if abs(p[0])==abs(p[2]))
        return len(corners)==80 and set(corners.values())=={2,4}
    assert joined()
    stock[1].apply_translation([.03,0,0])
    assert not joined()
    stock[1].apply_translation([-.03,0,0])
    stock.pop(0)
    assert not joined()


@pytest.mark.parametrize('travel',[0,.5,1])
def test_tracks(travel):
    parts = list(honmaru.screen(travel))
    guides = [m for r,m in parts if r=='guide']
    def captive():
        for m in guides:
            a,b = m.bounds
            rail = parts[int(a[1]>3)][1]
            v = rail.vertices
            grooves = v[np.isclose(v[:,1],.94 if a[1]<1 else 3.41),2]
            if not ((grooves<a[2]).sum()%4==2 and (grooves>b[2]).sum()%4==2
                    and np.isclose(a[1],.94 if a[1]<1 else 3.36)):
                return False
        return len(guides)==32
    assert captive()
    guides[14].apply_translation([0,0,.02])
    assert not captive()


def test_dais():
    stock = list(honmaru.dais())
    def seated():
        return all(sum(np.isclose(m.bounds[0,1],p.bounds[1,1]) and
                       p.bounds[0,2]<=m.bounds[0,2]<p.bounds[1,2]
                       for r,p in stock if r=='runner')==9 for role,m in stock if role=='deck')
    assert seated()
    stock.pop(4)
    assert not seated()
