import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.hikone_kaidan import fixed, flight, BAYS, moving, members
from core.architecture.timber_monuments import builder
from scripts import hikone_kaidan_plates as plates


def fit(parts,r):
    for i,(m,x,h,R) in enumerate(zip(parts,[0,-1.62,-1.89,1.62,1.89,0,-1.27,1.27],
                                      [2,.2,.07,.2,.07,1.14,.13,.13],
                                      [r,.4,.24,.4,.24,.25,.36,.36],strict=True)):
        np.testing.assert_allclose(m.bounds,[[x-h,-R,-R],[x+h,R,R]])
        if i:
            radii = np.linalg.norm(m.vertices[:,1:],axis=1)
            np.testing.assert_allclose(radii[radii<.22],np.full(96,r+.004*(i>=5)))
    assert (r+.004)*np.cos(np.pi/48)>r


def parts(r):
    return [m for role,m in [*fixed(r),*flight(r)] if role not in ('string','tread','nose','pier')]


@pytest.mark.parametrize('part,axis',list(product(range(8),range(3))))
def test_damage(part,axis):
    p = parts(.15)
    fit(p,.15)
    p[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(p,.15)


@pytest.mark.parametrize('r',[.12,.15,.19])
def test_stock(r):
    p = parts(r)
    fit(p,r)
    assert all(m.is_volume and m.body_count==1 for m in p)
    area = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in p)==pytest.approx(.8**2*.8+.72**2*.52+area*(
        .24**2*.28+.25**2*2.28+2.92*r*r-2.8*(r+.004)**2))


def test_export(tmp_path,monkeypatch):
    assert builder('hikone_kaidan') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==7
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
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,193))
        a = data(s['output'])
        np.testing.assert_allclose(a[0],node[key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        return node,a
    for j,pivot in enumerate(BAYS):
        n,q = channel(j,'rotation')
        assert n['translation']==list(pivot) and len(n['children'])==51
        a = 2*np.arctan2(q[:,0],q[:,3])
        np.testing.assert_allclose(a,(np.pi/2+np.arctan(.75))*(1-np.cos(np.linspace(0,2*np.pi,193)))/2,atol=4e-7)
        points = np.vstack([m.vertices for _,m in flight()])
        y,z = points[:,1:].T
        h = 5.75+np.outer(np.cos(a),y)-np.outer(np.sin(a),z)
        d = np.outer(np.sin(a),y)+np.outer(np.cos(a),z)
        assert h.min()>.05 and h.max()<16.5 and d.max()<.53
        assert d[96].min()>-.52
    assert len(moved)==357 and moved.isdisjoint(roots)
