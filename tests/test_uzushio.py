from collections import Counter
import numpy as np
import pytest
from core.architecture import uzushio as sea
from core.architecture.timber_monuments import builder


def fits(parts):
    socket,bush,thrust,keeper,pin,top,bottom = parts
    def points(m):
        return set(map(tuple,m.vertices.round(6)))
    def profile(m):
        return {(x,z) for x,y,z in points(m)}
    seam = points(top)&points(bottom)
    return (len(points(socket)&points(bush))==96 and
            len(profile(pin)&profile(bush)&profile(thrust)&profile(keeper))==4 and
            np.allclose([m.bounds[:,1] for m in parts],
                        [[-3,-1.8],[-3,-1.8],[-1.8,-1.5],[-3.3,-3],[-4.08,-1.5],
                         [-3.42-1.08/14,-3.3],[-3.54,-3.42+1.08/14]]) and
            len(seam)==4 and all(abs(y+3.42-z/14)<1e-6 for x,y,z in seam) and
            {(x,y) for x,y,z in points(top)|points(bottom) if y in (-3.54,-3.3)} ==
            {(x,y) for x,y,z in points(pin) if abs(x)==.12})


@pytest.mark.parametrize('index',range(7))
def test_bearing_damage(index):
    parts = [m for _,m in sea.bearing()]
    assert fits(parts)
    parts[index].apply_translation([.03,0,0])
    assert not fits(parts)


@pytest.mark.parametrize('stop',range(13))
def test_sweep(stop):
    stock = list(sea.swing(stop))
    socket,bush = [m for r,m in stock[:2]]
    assert len(set(map(tuple,socket.vertices.round(6))) & set(map(tuple,bush.vertices.round(6))))==96
    deck = [m for r,m in stock if r=='plank']
    assert len(deck)==200
    assert deck[-1].centroid == pytest.approx([19.9*np.cos(stop*np.pi/24),.08,-19.9*np.sin(stop*np.pi/24)])
    # Entire swept disc, not just the sampled azimuths, clears the fixed roads.
    assert max(np.hypot(*m.vertices[:,[0,2]].T).max() for _,m in stock)<21


def test_causeway():
    c = Counter(r for r,m in builder('uzushio')(stop=0))
    assert c['shinbashira']==4 and c['gatepost']==8 and c['toe']==2
    assert c['transom']==18 and c['raker']==64 and c['webbrace']==112
    assert c.total()>28000
