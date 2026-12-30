import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import ogaki_mai as parade
from core.architecture.timber_monuments import builder
from scripts import ogaki_mai_plates as plates


def joint(r):
    parts = [next(parade.leaf(i,r))[1] for i in range(-6,7)]
    return parts+[m.apply_translation([-parade.REACH,0,0]) for _,m in list(parade.sleeve('jade',r))[3:]]


def fit(parts,r):
    seats = [(.04*i,.016,r+.003) for i in range(-6,7)]
    seats += [(.02,.30,r),(-.31,.03,.134),(.31,.03,.134)]
    seats += [(.04*i+.02,.003,r+.003) for i in range(-6,6)]
    assert len(parts)==len(seats)
    for m,(z,h,radius) in zip(parts,seats):
        for dx,dz in product([-radius,radius],[-h,h]):
            assert np.linalg.norm(m.vertices-[dx,0,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(28),range(3))))
def test_damage(n,d):
    parts = joint(.075)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('r',[.065,.075,.085])
def test_stock(r):
    parts = joint(r)
    fit(parts,r)
    assert r<(r+.003)*np.cos(np.pi/48)
    assert all(m.is_volume for m in parts)
    for m in parts[:13]+parts[16:]:
        assert m.euler_number==0
        assert np.linalg.norm(m.vertices[:,:2],axis=1).min()==pytest.approx(r+.003)
    layers = sorted((m.bounds[0,2],m.bounds[1,2]) for m in parts[:13]+parts[14:])
    assert all(a[1]<b[0] for a,b in zip(layers,layers[1:]))


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    tracks = {}
    moved = set()
    roots = doc['scenes'][0]['nodes']
    assert len(anim['channels'])==27*26
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output']).astype(float)
        np.testing.assert_allclose(a[[0,-1]],[node[key]]*2,atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==83*26
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        for s in (-1,1):
            arm = next(groups)
            np.testing.assert_allclose(arm['origin'],np.array(site)+[s*.76,0,-.88])
            wrist = arm['origin']+parade.REACH*radial(arm)
            assert np.ptp(wrist[:,1])>1.77
            angles = []
            for i in range(13):
                g = next(groups)
                np.testing.assert_allclose(g['translation'],wrist,atol=6e-6,rtol=0)
                x,y,z = radial(g).T
                angles.append(np.arctan2(y,x))
            gaps = s*np.diff(np.unwrap(angles,axis=0),axis=0)
            assert gaps.min()>.019 and gaps.max()<.241
            assert gaps.sum(0).max()>2.87 and gaps.sum(0).min()<.25
            assert np.ptp(gaps,axis=0).max()<1e-6


def test_export(tmp_path,monkeypatch):
    assert builder('ogaki_mai') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'mai.glb'
    plates.build(path)
    check(path)
