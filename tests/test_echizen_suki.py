import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.echizen_suki import bearing, groups, members, shaft, SITES
from core.architecture.timber_monuments import builder
from scripts import echizen_suki_plates as plates


def fit(parts,r):
    fork,bush,k1,k2,axle = parts
    for m,half,center in [(fork,[.56,2.54,.3],[0,-1.86,0]),(bush,[.35,.35,.3],[0,0,0]),
                          (k1,[.72,.08,.08],[0,.43,-.15]),(k2,[.72,.08,.08],[0,.43,.15]),
                          (axle,[r,r,2.96],[0,0,0])]:
        np.testing.assert_allclose(m.bounds, np.array(center)+np.outer([-1,1],half),atol=1e-8)
    assert np.hypot(*bush.vertices[:,:2].T).min()==pytest.approx(r+.005)
    assert (r+.005)*np.cos(np.pi/40)>r


def stock(r):
    return [m for _,m in bearing(r)]+[next(shaft(r))[1]]


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_shift(part,axis):
    parts = stock(.16)
    fit(parts,.16)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.16)


@pytest.mark.parametrize('r',[.14,.16,.18])
def test_stock(r):
    parts = stock(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    blank = 1.12*5.08*.6
    bore = 20*np.sin(np.pi/20)*(r+.005)**2*.6
    assert sum(m.volume for m in parts[:-1])==pytest.approx(blank-.7*.33*.6-bore+2*1.02*.16**2)


def test_rig(tmp_path,monkeypatch):
    assert builder('echizen_suki') is members
    def moving():
        for p,stock in groups():
            for role,m in stock:
                yield role,m.apply_translation(p)
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==45
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        bay,i = divmod(j,3)
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert idx in roots
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,385))
        q = data(s['output'])
        field = c['target']['path']
        np.testing.assert_allclose(q[0],node[field],atol=1e-6)
        np.testing.assert_allclose(q[0],q[-1],atol=1e-6)
        if i<2:
            assert field=='rotation'
            np.testing.assert_allclose(node['translation'],np.array(SITES[bay])+[(2*i-1)*1.65,0,0])
            np.testing.assert_allclose(q[:,:2],0)
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
            if not i:
                first = q
            else:
                np.testing.assert_array_equal(q,first)
        else:
            assert field=='translation'
            a = 2*np.arctan2(first[:,2],first[:,3])
            delta = q-SITES[bay]
            np.testing.assert_allclose(delta,.78*np.column_stack((np.cos(a),np.sin(a),0*a)),atol=2e-6)
            # Chord sag between LINEAR translation keys stays inside eye clearance.
            assert .78*(1-np.cos(np.abs(np.diff(a)).max()/2))+2e-6 < .094*np.cos(np.pi/36)-.09
            assert delta[:,1].min()-3.04< -3.32 <delta[:,1].max()-3.18
            assert delta[:,1].min()-3.18> -4.4
            assert delta[:,0].max()+2<3.11 and delta[:,0].min()-2> -2.41
    assert len(moved)==2010 and moved.isdisjoint(roots)
    return len(moved)
