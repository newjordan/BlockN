from collections import Counter
from math import pi, sin
import numpy as np
import pytest
from core.architecture.choshi import BANDS, N, vat, hoop
from core.architecture.timber_monuments import builder


def gap(mesh):
    p = mesh.vertices
    return np.linalg.norm(p[:,[0,2]],axis=1)+.08*p[:,1]-2.2


def seated(mesh):
    return np.allclose(np.sort(gap(mesh)),np.repeat([0,.07],2*N),atol=1e-8)


@pytest.mark.parametrize('level',BANDS)
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_drive_damage(level,delta):
    band = hoop(level)
    assert seated(band)
    band.apply_translation(delta)
    assert not seated(band)


def test_drive_clearance():
    for level in BANDS:
        for lift in np.linspace(0,.25,51):
            m = hoop(level,lift)
            assert m.is_volume
            assert gap(m).min()==pytest.approx(max(0,.08*lift-.004))
    with pytest.raises(ValueError):
        hoop(1,-.01)


def test_croze_closure():
    stock = [m for _,m in vat()]
    head = stock[96]
    for i in range(N):
        foot,groove,body = stock[3*i:3*i+3]
        assert np.allclose(foot.vertices[[2,3,6,7],1],.24)
        assert np.allclose(body.vertices[[0,1,4,5],1],.4)
        for p in groove.vertices[:4]:
            assert np.linalg.norm(head.vertices-p,axis=1).min()<1e-9
        for j in range(3):
            assert np.allclose(stock[3*i+j].vertices[1::2],stock[3*((i+1)%N)+j].vertices[::2])
    def frustum(r,h):
        top = r-.08*h
        return N*sin(2*pi/N)*h*(r*r+r*top+top*top)/6
    expected = frustum(2.2,3.8)-frustum(1.92,3.8)+frustum(1.92,.4)-frustum(1.92,.24)
    assert sum(m.volume for m in stock[:97])==pytest.approx(expected)


def test_terraces():
    c = Counter(role for role,_ in builder('choshi')())
    assert c['spire']==3 and c['moromi']==48 and c['hoop']==192
    assert c['walk']==48 and c['kawara']==19440
