import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.nagasaki_uroko import socket, members
from core.architecture.timber_monuments import builder
from scripts import nagasaki_uroko_plates as plates


def fit(parts,w):
    pole,beam,key = parts
    np.testing.assert_allclose(pole.bounds,[[-.29,-7,-.36],[.29,.78,.36]])
    np.testing.assert_allclose(beam.bounds,[[-.23,0,-1.8],[.23,.48,1.8]])
    np.testing.assert_allclose(key.bounds,[[-w,.48,-.54],[w,.62,.54]])
    # Compare actual mouth and shoulder corners for both tenons.
    for m in (beam,pole):
        corners = set(map(tuple,m.vertices))
        assert set(product((-.2,.2),(0,.48),(-.28,-.1,.1,.28))) <= corners
    assert set(product((-w,w),(.48,.62),(-.28,-.1,.1,.28))) <= corners


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = [m for _,m in socket()]
    fit(parts,.064)
    parts[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.064)


@pytest.mark.parametrize('w',[.05,.064,.08])
def test_lock(w):
    parts = [m for _,m in socket(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    expected = .58*7*.72+.46*.48*3.6+.4*.36*.3+2*w*.14*(1.08-.36)
    assert sum(m.volume for m in parts)==pytest.approx(expected)


def test_dance(tmp_path,monkeypatch):
    assert builder('nagasaki_uroko') is members
    monkeypatch.setattr(plates,'static',lambda:())
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==363
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    tracks = {}
    t = np.arange(481)/60
    for c in anim['channels']:
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),t)
        a = data(sampler['output'])
        i,key = c['target']['node'],c['target']['path']
        np.testing.assert_allclose(a[0],nodes[i][key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        tracks[i,key] = a
    def angle(i):
        q = tracks[i,'rotation']
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,:2].any()
        return 2*np.arctan2(q[:,2],q[:,3])
    moved = set()
    for j,i in enumerate(roots[-147:]):
        k,b = divmod(j,49)
        x = b//2
        p = tracks[i,'translation']
        y = 11+k*11+3*np.sin(np.pi*(x/6-t/4)+2*k)
        np.testing.assert_allclose(p,np.column_stack((0*t+3*x-36,y,0*t+12*k)),atol=2e-6)
        kids = nodes[i]['children']
        if b%2:
            child, = kids
            kids = nodes[child]['children']
            u,v = angle(i),angle(child)
            a,d,z = tracks[i,'scale'].T
            np.testing.assert_allclose(a*d*z,1,atol=2e-7)
            # Both basis vectors: seam stays vertical, longitudinal edge meets next hoop.
            for theta,dx,dy in [(v,1,np.sin(np.pi*((x+1)/6-t/4)+2*k)-np.sin(np.pi*(x/6-t/4)+2*k)),(v+np.pi/2,0,1)]:
                edge = (a*np.cos(theta)+1j*d*np.sin(theta))*np.exp(1j*u)
                np.testing.assert_allclose(edge,dx+1j*dy,atol=3e-7)
        moved.update(kids)
    assert len(moved)==15309 and moved.isdisjoint(roots)
