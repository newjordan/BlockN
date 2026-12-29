from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture import hirosaki_renge as lotus
from core.architecture.timber_monuments import builder
from scripts import hirosaki_renge_plates as plates


def fit(parts,r):
    assert len(parts)==8
    for i,(role,m) in enumerate(parts):
        x = [0,-.72,.72,-.52,-.26,0,.26,.52][i]
        h = [.67,.05,.05][i] if i<3 else .124
        np.testing.assert_allclose(m.bounds[:,0],[x-h,x+h])
        radius = np.linalg.norm(m.vertices[:,1:],axis=1)
        bore = .149 if i in (1,2) else r+.005*(role=='tongue')
        assert np.isclose(radius,bore).sum()==96
        if i>=3:
            np.testing.assert_allclose(m.bounds[:,1],[-.17,.49] if i%2==0 else [-.49,.17])


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_damage(i,d):
    parts = list(lotus.comb())
    parts[i][1].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.094)


@pytest.mark.parametrize('r',[.08,.094,.11])
def test_stock(r):
    parts = list(lotus.comb(r))
    fit(parts,r)
    assert all(m.is_volume for _,m in parts)
    area = 24*np.sin(np.pi/24)
    assert r<(r+.005)*np.cos(np.pi/48)
    for role,m in parts[3:]:
        hole = r+.005*(role=='tongue')
        assert m.volume==pytest.approx(.248*(.34*.66-area*hole**2))


def test_sweep():
    # Each folded wing stays inside its own 45 degree sector through bloom.
    for tip in (False,True):
        v = np.vstack([m.vertices for _,m in lotus.segment(tip)])
        for w in np.linspace(0,1,101):
            a = np.radians(74*w)
            b = a-tip*np.radians(50*w*w)
            radial = 2.25+tip*lotus.PITCH*np.sin(a)+v[:,1]*np.sin(b)+v[:,2]*np.cos(b)
            assert np.all(abs(v[:,0])<radial*np.tan(np.pi/8))
            assert np.hypot(radial,v[:,0]).max()<8.5


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    nodes = doc['nodes']
    roots = set(doc['scenes'][0]['nodes'])
    t = np.arange(601)/60
    assert len(anim['channels'])==176
    moved = set()
    for j,(p,f) in enumerate(lotus.axes()):
        for tip in range(2):
            c = anim['channels'][2*j+tip]
            idx = c['target']['node']
            assert c['target']['path']=='rotation' and (idx in roots)==(not tip)
            node = nodes[idx]
            np.testing.assert_allclose(node['translation'],[0,2.8,0] if tip else p)
            if tip:
                assert idx==parent['children'][-1]
            else:
                parent = node
            moved.update(node['children'] if tip else node['children'][:-1])
            sampler = anim['samplers'][c['sampler']]
            np.testing.assert_allclose(data(sampler['input']).ravel(),t)
            q = data(sampler['output']).astype(float)
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
            w = np.sin(np.pi*t/10)**(2+j//8%4+j%2)
            angle = np.radians(-50*w*w if tip else 74*w)
            np.testing.assert_allclose(q[:,:3],np.sin(angle[:,None]/2)*f[:,0],atol=1e-7)
            np.testing.assert_allclose(q[:,3],np.cos(angle/2))
    assert moved.isdisjoint(roots) and len(moved)==88*(60+53)


def test_export(tmp_path,monkeypatch):
    assert builder('hirosaki_renge') is lotus.members
    monkeypatch.setattr(plates,'members',lotus.moving)
    path = tmp_path/'bloom.glb'
    plates.build(path)
    check(path)
