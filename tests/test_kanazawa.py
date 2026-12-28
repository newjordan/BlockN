from collections import Counter
import numpy as np
import pytest
from core.architecture.kanazawa import crown, pine
from core.architecture.timber_monuments import builder


def seated(parts):
    neck,cap,*bars = parts
    for bar,axis in zip(bars,[0,2]):
        if abs(bar.centroid[axis])>1e-7:
            return False
        for stock in (neck,cap):
            # Match each of four bar arrises at both mouths of the bore.
            for corner in bar.vertices:
                v = stock.vertices
                d = np.delete(v-corner,axis,axis=1)
                if not np.any((np.linalg.norm(d,axis=1)<1e-7)&(v[:,axis]*corner[axis]>0)):
                    return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_shift(i,d):
    parts = [m for _,m in crown()]
    assert seated(parts)
    parts[i].apply_translation(.017*d)
    assert not seated(parts)


def test_partition():
    parts = [m for _,m in crown()]
    assert all(m.is_volume for m in parts)
    envelope = .44**2+1.16**2*.64+.22**2*.22+2*.1**2*(1.58-1.16)
    assert sum(m.volume for m in parts)==pytest.approx(envelope)


def endpoints(m):
    v = m.vertices[m.vertices[:,1].argsort()]
    return v[:4].mean(0),v[4:].mean(0)


@pytest.mark.parametrize('height',[12,14,16,18])
def test_rig(height):
    rig = list(pine(height))
    ropes = [m for r,m in rig if r=='rope']
    tips = [endpoints(m)[1] for r,m in rig if r=='bough'][::3]
    assert len(ropes)==len(tips)==40
    for rope,tip in zip(ropes,tips):
        foot,head = endpoints(rope)
        assert foot==pytest.approx(tip)
        assert head[1]==pytest.approx(height+.31)
        assert max(abs(head[[0,2]]))==pytest.approx(.58)


def test_winter_palace():
    c = Counter(r for r,_ in builder('kanazawa')())
    assert c['collar']==c['lower']==c['upper']==9
    assert c['rope']==360 and c['bough']==1080
    assert c['frost']==21420 and c['bracket']==216 and c['spine']==3
