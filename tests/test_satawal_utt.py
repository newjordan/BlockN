from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import satawal_utt as shore
from core.architecture.timber_monuments import builder


def seated(parts,w):
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,j in [(-8,1),(8,4)]:
        for loop,a in [(parts[j+1],-.24),(parts[j+2],.12)]:
            for z,s,d in product([a,a+.12],[-1,1],[0,w]):
                for y in (6,6.6):
                    corner(parts[0],x+s*(.46+d),y,z)
                corner(parts[j],x+s*.4,5.4-d,z)
                for y in (5.4-d,6.6+d):
                    corner(loop,x+s*(.46+d),y,z)


@pytest.mark.parametrize('w',[.08,.12,.18])
def test_reeving(w):
    parts = [m for _,m in shore.bent(w)]
    seated(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-14,-2,0,0,-2,0,0]
    assert parts[0].volume==pytest.approx(18*.6*.8-8*w*.12*.6)
    assert parts[1].volume==pytest.approx(6*.8*.8-2*w*.12*.8)
    assert parts[2].volume==pytest.approx(.12*((.92+2*w)*(1.2+2*w)-.92*1.2))


@pytest.mark.parametrize('i,k',list(product(range(7),range(3))))
def test_damage(i,k):
    parts = [m for _,m in shore.bent()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        seated(parts,.12)


def test_yard():
    assert builder('satawal_utt') is shore.members
    counts = Counter(r for r,_ in shore.loft())
    assert counts['trunk']==30 and counts['sennit']==60
    assert counts['rafter']==122 and counts['boom']==7
    assert sum(counts[r] for r in ('palm','leaf','straw'))==4464
