from collections import Counter
import numpy as np
import pytest
from core.architecture.sado_maki import pair, rotor
from core.architecture.timber_monuments import builder


def fit(parts):
    shaft,key,low,high,*staves = parts
    np.testing.assert_allclose(key.bounds,[[.17,0,-.08],[.33,5,.08]])
    for p in key.vertices:
        if p[0]==.17:
            assert np.linalg.norm(shaft.vertices-p,axis=1).min()<1e-9
    for plate,y in [(low,.5),(high,1.8)]:
        for pin in staves+[key]:
            for x,h,z in pin.vertices:
                if pin is key and x<.3:
                    continue
                if pin is not key:
                    assert h in (.43,2.17)
                q = [x,y+.3*(h>1),z]
                assert np.linalg.norm(plate.vertices-q,axis=1).min()<1e-9


@pytest.mark.parametrize('index',range(16))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = [m for _,m in rotor(True)][:16]
    fit(parts)
    parts[index].apply_translation(.052*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_fill():
    shaft,key,low,high,*pins = [m for _,m in rotor(True)][:16]
    for plate in (low,high):
        fill = (shaft.volume+key.volume)/5+sum(p.volume/1.74 for p in pins)
        assert plate.volume/.3+fill==pytest.approx(3.5**2)


def test_indexing():
    # A separating tooth axis for every pin/tooth pair, using actual corners.
    for angle in np.linspace(0,np.pi/6,61):
        m = list(pair(angle))
        pins = np.array([v.vertices[:,[0,2]] for r,v in m if r=='stave'])
        for role,v in m:
            if role!='cog':
                continue
            tip = v.vertices[:,[0,2]]-[1.5,0]
            d = tip[np.linalg.norm(tip,axis=1)>1].mean(0)/1.62
            axes = np.array([d,[-d[1],d[0]]]).T
            a,b = (pins-[1.5,0])@axes,tip@axes
            assert ((a.min(1)>b.max(0))|(a.max(1)<b.min(0))).any(1).all()


def test_ascent():
    c = Counter(r for r,_ in builder('sado_maki')())
    assert c['cog']==c['stave']==72 and c['feather']==12
    assert c['strut']>=126 and c['kawara']>35000
