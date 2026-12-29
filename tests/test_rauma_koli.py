from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.rauma_koli import splice, shell
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    for beam,edge in zip(parts,(0,1.2)):
        for h,a,b in product((edge,.6),(-.21,.21),(-.2,.2)):
            k = 1+draft*(h-.6)
            for m in (beam,parts[2]):
                assert np.linalg.norm(m.vertices-[a*k,h,b*k],axis=1).min()<1e-8
        for x,h in ((-1.4,.35),(1.4,.85)):
            assert np.linalg.norm(beam.vertices-[x,h,.5],axis=1).min()<1e-8


@pytest.mark.parametrize('draft',[0,.06,.18])
def test_beds(draft):
    parts = [m for _,m in splice(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def integral(h):
        return h+draft*draft*h**3/3
    extra = .42*.4*2*(integral(.88)-integral(.6))
    assert sum(m.volume for m in parts)==pytest.approx(14.4+extra)


@pytest.mark.parametrize('i,a',list(product(range(3),range(3))))
def test_damage(i,a):
    parts = [m for _,m in splice()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.06)


def test_strakes():
    for s,x in product((-1,1),(0,21,41)):
        panels = [shell(x,x+1,j,36,0,.19,s) for j in range(36)]
        assert all(m.is_volume for m in panels)
        for a,b in zip(panels,panels[1:]):
            assert len(set(map(tuple,a.vertices)) & set(map(tuple,b.vertices)))==4


def test_assembly():
    c = Counter(r for r,_ in builder('rauma_koli')())
    assert (c['lock'],c['mast'],c['rib'],c['seat'],c['pile'])==(21,174,6264,966,891)
    assert sum(c[k] for k in ('white','red','tar','ochre'))==18144+156


def test_mast_bearing():
    from core.architecture.rauma_koli import hull
    frames = iter(hull())
    count = 0
    for role,m in frames:
        if role=='mast':
            for _ in range(36):
                _,rib = next(frames)
            assert len(set(map(tuple,m.vertices)) & set(map(tuple,rib.vertices)))==4
            count += 1
    assert count==58
