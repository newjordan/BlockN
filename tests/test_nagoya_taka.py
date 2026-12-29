import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.nagoya_taka import socket, groups, members, primary
from core.architecture.timber_monuments import builder
from scripts import nagoya_taka_plates as plates


def fit(parts,w):
    seat,quill,pin = parts
    for m,left,right,h in [(seat,.32,.72,.29),(quill,.4,.94,.1332)]:
        np.testing.assert_allclose(m.bounds,[[left,-h,-.19],[right,h,.19]])
        x,y,z = m.vertices.T
        mask = abs(y)<.17
        np.testing.assert_allclose(abs(y[mask]),.09*(1+1.5*np.maximum(0,.72-x[mask])))
        bore = (x>.46)&(x<.66)&(abs(z)<.1)
        assert bore.any()
        np.testing.assert_allclose(abs(x[bore]-.56),w)
        np.testing.assert_allclose(abs(z[bore]),w)
    x,y,z = pin.vertices.T
    np.testing.assert_allclose(abs(x-.56),w)
    np.testing.assert_allclose(abs(z),w)
    np.testing.assert_allclose(abs(y),.34)


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_damage(part,axis):
    p = [m for _,m in socket()]
    fit(p,.045)
    p[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(p,.045)


@pytest.mark.parametrize('w',[.04,.05,.07])
def test_stock(w):
    p = [m for _,m in socket(w)]
    fit(p,w)
    assert all(m.is_volume and m.body_count==1 for m in p)
    assert sum(m.volume for m in p)==pytest.approx(.38*(.4*.58+.22*.18)+.1*4*w*w)


def test_export(tmp_path,monkeypatch):
    assert builder('nagoya_taka') is members
    def moving():
        for pivot,stock in groups():
            for role,m in stock:
                yield role,m.apply_translation(pivot)
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==112
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def channel(i,key):
        c = anim['channels'][i]
        assert c['target']['path']==key
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,4,193))
        a = data(s['output'])
        np.testing.assert_allclose(a[0],node[key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        return node,a
    for bay in range(7):
        for i in range(8):
            pair = []
            for side in range(2):
                n,q = channel(16*bay+8*side+i,'rotation')
                assert len(n['children'])==15
                np.testing.assert_allclose(q[:,:2],0)
                np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
                angle = 2*np.arctan2(q[:,2],q[:,3])*(2*side-1)
                pair.append(angle)
                assert np.rad2deg(angle.max())==pytest.approx(64)
                assert angle.argmin()==8*bay+3*i
            np.testing.assert_allclose(*pair)
    assert len(moved)==1680 and moved.isdisjoint(roots)


def test_sweep():
    for i in range(8):
        x,y,z = np.vstack([m.vertices for _,m in primary(i)]).T
        assert abs(z).max()<=.19  # 400 mm pitch
        a = np.deg2rad(np.arange(65))[:,None]
        reach = x*np.cos(a)-y*np.sin(a)
        assert reach.min()>-.52 and reach.max()<5
        assert (x*np.sin(a)+y*np.cos(a)).max()<5
