from collections import Counter
import numpy as np
import pytest
from core.architecture.tirol_salz import tackle, OFFSET, PITCH
from core.architecture.timber_monuments import builder


def seated(parts):
    wheel = parts[-1]
    if not np.allclose(wheel.bounds.mean(0),0):
        return False
    for s,(jaw,key,ring) in zip((-1,1),(parts[:3],parts[3:6])):
        if not np.allclose(ring.bounds.mean(0),[0,0,s*.38]):
            return False
        for x in (-.24,.24):
            for end in (-1,1):
                if not np.isclose(jaw.vertices,[x,s*.04,end]).all(1).any():
                    return False
                for y in (s*.04,end*.0242):
                    if not np.isclose(key.vertices,[x,y,end*1.1]).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(part,shift):
    parts = [m for _,m in tackle()]
    assert seated(parts)
    parts[part].apply_translation(shift)
    assert not seated(parts)


def test_capture():
    for angle in np.linspace(0,2*np.pi,73):
        parts = [m for _,m in tackle(angle)]
        assert seated(parts)
        jaw,key,ring = parts[:3]
        assert np.isclose(2*key.volume,.48*.08*2.2)
        radii = lambda m: np.linalg.norm(m.vertices[:,:2],axis=1)
        assert max(radii(jaw)) < min(radii(ring))*np.cos(np.pi/48)
        assert max(radii(jaw)) < min(radii(parts[-1]))*np.cos(np.pi/48) < max(radii(ring))
        assert np.isclose(parts[-1].bounds[0,2]-ring.bounds[1,2],.02)


def test_route():
    c = Counter()
    for role,m in builder('tirol_salz')():
        c[role] += 1
        if role=='sheave':
            x,y,z = m.bounds.mean(0)
            assert np.isclose((7+PITCH*x+OFFSET-y)/np.hypot(1,PITCH),1.07)
    assert c['sheave']==54 and c['feather']==108 and c['salt']==48
    assert c['kawara']==33048 and c['kusabi']==324 and c['pier']==189
