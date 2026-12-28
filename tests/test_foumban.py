from collections import Counter
from math import tan
import numpy as np
import pytest
from core.architecture.foumban import BAY, R, saddle, crown
from core.architecture.timber_monuments import builder


def fits(parts):
    inner,outer,beam,seat,pin = parts
    if not np.allclose(pin.bounds,[[-.08,-.46,-.08],[.08,.94,.08]]):
        return False
    for m in (beam,seat):
        # Bore corners in both members must follow the drift axis.
        for x in (-.08,.08):
            for z in (-.08,.08):
                if np.sum(np.linalg.norm(m.vertices[:,[0,2]]-[x,z],axis=1)<1e-7)!=2:
                    return False
    if not np.isclose(seat.bounds[1,1],0) or not np.isclose(beam.bounds[0,1],.12):
        return False
    for rail,d in [(inner,-.4),(outer,.4)]:
        for x in (-.24,0,.24):
            for z in (d-.16,d+.16):
                h = .12 if not x else .26
                if np.linalg.norm(rail.vertices-[x,h,z],axis=1).min()>1e-7:
                    return False
                if not np.isclose(beam.vertices[np.isclose(beam.vertices[:,0],x),1].min(),h):
                    return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(index,delta):
    parts = [m for _,m in saddle()]
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_seats_and_bores():
    parts = [m for _,m in saddle()]
    assert fits(parts)
    notch = .48*(.54-.19)*.32
    assert sum(m.volume for m in parts[:2])==pytest.approx(4*R*tan(BAY/2)*.32*.54-2*notch)
    bore = .16**2
    assert parts[2].volume==pytest.approx(.48*2*(.8-.19)-bore*(.8-.12-.14/6))
    assert parts[3].volume==pytest.approx((.96*1.4-bore)*.46)


def test_mitres_close():
    rings = [[m for r,m in crown(i*BAY) if r=='hoop'] for i in range(16)]
    for i,pair in enumerate(rings):
        for a,b in zip(rings[i-1],pair):
            distances = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
            assert (distances<1e-7).sum()==6


def test_compound():
    c = Counter(r for r,_ in builder('foumban')())
    assert c['hoop']==224 and c['principal']==c['saddle']==112
    assert c['pillar']==448 and c['rush']+c['straw']+c['black']==9072
