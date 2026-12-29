import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.matsumoto_mato import standard, groups, members, SITES, LENGTH, fan, crank
from core.architecture.timber_monuments import builder
from scripts import matsumoto_mato_plates as plates


def fit(parts,w):
    expected = [([.42,2.125,.4],[0,-.875,0])]
    for h in (-.7,.7):
        expected.extend([([.2,.2,.46],[0,h,.06]),([.56,w,w],[0,h,0]),
                         ([.14,.14,.21],[0,h,-.61]),([.22,.22,.04],[0,h,-.78])])
    for m,(half,c) in zip(parts,expected,strict=True):
        np.testing.assert_allclose(m.bounds,c+np.outer([-1,1],half),atol=1e-8)


@pytest.mark.parametrize('part,axis',list(product(range(9),range(3))))
def test_shift(part,axis):
    parts = [m for _,m in standard()]
    fit(parts,.08)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('w',[.06,.08,.1])
def test_stock(w):
    parts = [m for _,m in standard(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts+[m for _,m in [*fan(),*crank()]])
    volume = sum(parts[i].volume for i in (0,1,2,5,6))
    assert volume==pytest.approx(.84*4.25*.8+2*(.16*.12+.28*(2*w)**2))


def test_rig(tmp_path,monkeypatch):
    assert builder('matsumoto_mato') is members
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
    assert len(anim['channels'])==27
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
            np.testing.assert_allclose(node['translation'],np.array(SITES[bay])+[0,(2*i-1)*.7,0])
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
            np.testing.assert_allclose(delta,LENGTH*np.column_stack((np.cos(a),np.sin(a),0*a)),atol=2e-6)
            # Chord sag between LINEAR translation keys stays inside eye clearance.
            assert LENGTH*(1-np.cos(np.abs(np.diff(a)).max()/2))+2e-6 < .115*np.cos(np.pi/36)-.11
            assert np.ptp(delta[:,1])==pytest.approx(2*LENGTH*np.sin(np.deg2rad(43)))
            assert delta[:,1].min()+3-.7-.245>0
            assert 1.4*np.cos(np.abs(a).max())>2*.245
    assert len(moved)==1017 and moved.isdisjoint(roots)
    return len(moved)
