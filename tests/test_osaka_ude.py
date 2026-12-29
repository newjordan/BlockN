import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.osaka_ude import joint, groups, members, LENGTH
from core.architecture.timber_monuments import builder
from scripts import osaka_ude_plates as plates


def fit(parts,r):
    for i,(m,(a,b)) in enumerate(zip(parts,[(-.32,-.15),(.15,.32),(-.14,.14),
                                            (-.4,.4),(-.4,-.32),(.32,.4)],strict=True)):
        x,y,z = m.vertices.T
        np.testing.assert_allclose(np.unique(z),[a,b])
        radii = np.hypot(x,y)
        if i==3:
            np.testing.assert_allclose(radii.max(),r)
            np.testing.assert_allclose([x.mean(),y.mean()],0,atol=1e-8)
        else:
            bore = np.sort(radii)[:72]
            np.testing.assert_allclose(bore,r+.004*(i==2))


@pytest.mark.parametrize('part,axis',list(product(range(6),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in joint()]
    fit(parts,.108)
    parts[part].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.108)


@pytest.mark.parametrize('r',[.09,.108,.13])
def test_stock(r):
    parts = [m for _,m in joint(r)]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert (r+.004)*np.cos(np.pi/36)>r
    area = 18*np.sin(np.pi/18)
    blank = parts[0].volume/.17+area*r*r
    assert sum(m.volume for m in parts)==pytest.approx(.62*blank+area*(
        .16*.21**2+.30*r*r-.28*(r+.004)**2))


def test_rig(tmp_path,monkeypatch):
    assert builder('osaka_ude') is members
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
    assert len(anim['channels'])==30
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        arm,i = divmod(j,3)
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert c['target']['path']=='rotation'
        side = 2*(arm%2)-1
        if not i:
            assert idx in roots
            np.testing.assert_allclose(node['translation'],[12*(arm//2-2)+side,8,0])
            angle = 0
        else:
            assert idx not in roots and idx in parent['children']
            np.testing.assert_allclose(node['translation'],[0,-LENGTH[i-1],0])
        parent = node
        moved.update(k for k in node['children'] if 'mesh' in doc['nodes'][k])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,385))
        q = data(s['output'])
        np.testing.assert_allclose(q[0],node['rotation'],atol=1e-6)
        np.testing.assert_allclose(q[0],q[-1],atol=1e-6)
        np.testing.assert_allclose(q[:,:2],0)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        a = side*np.rad2deg(2*np.arctan2(q[:,2],q[:,3]))
        angle += a
        if i<2:
            np.testing.assert_allclose([a.min(),a.max()],[(28,64),(29,67)][i],atol=2e-5)
        else:
            np.testing.assert_allclose(angle,90,atol=3e-5)
    assert len(moved)==320 and moved.isdisjoint(roots)
    return len(moved)
