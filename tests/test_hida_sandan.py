import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.hida_sandan import saddle, rocker, jaw, moving, members, SITES
from core.architecture.timber_monuments import builder
from scripts import hida_sandan_plates as plates


def fit(parts,r):
    bed,lid,left,a,right,b,foot = parts
    for m,s in [(bed,-1),(lid,1)]:
        x,y,z = m.vertices.T
        np.testing.assert_allclose(abs(x),.4)
        assert (s*y>=0).all()
        radii = np.hypot(y,z)
        np.testing.assert_allclose(np.sort(radii)[:50],r)
    np.testing.assert_allclose(foot.bounds,[[-.4,-1.2,-.5],[.4,-.5,.5]])
    for s,strap,hook in [(-1,left,a),(1,right,b)]:
        np.testing.assert_allclose(strap.bounds,[[-.28,-.94,s*.57-.07],[.28,.5,s*.57+.07]])
        np.testing.assert_allclose(hook.bounds,[[-.28,.5,s*.44-.2],[.28,.64,s*.44+.2]])


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_damage(i,d):
    parts = [m for _,m in saddle()]
    fit(parts,.22)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.22)


@pytest.mark.parametrize('r',[.18,.22,.26])
def test_split(r):
    parts = [m for _,m in saddle(r)]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].volume+parts[1].volume==pytest.approx(.8*(1-24*r*r*np.sin(np.pi/24)))
    barrel = next(rocker(r))[1]
    assert np.linalg.norm(barrel.vertices[:,1:],axis=1).min()*np.cos(np.pi/48)>r


def test_clearance():
    # Even the enclosing swept sphere misses the preceding bank's rear eave.
    reach = max(np.linalg.norm(m.vertices[:,1:],axis=1).max() for _,m in rocker())
    reach = max(reach,6+max(np.linalg.norm(m.vertices[:,1:],axis=1).max() for _,m in jaw()))
    z = np.unique(np.array(SITES)[:,2])
    assert np.diff(z).min()>reach+5.5


def test_nested(tmp_path,monkeypatch):
    assert builder('hida_sandan') is members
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
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    t = np.arange(481)/60
    for j,p in enumerate(SITES):
        phase = np.pi*(t-j/5)/4
        chin,head = anim['channels'][2*j:2*j+2]
        a,b = [c['target']['node'] for c in (chin,head)]
        assert b in roots and a not in roots and nodes[b]['children'][-1]==a
        assert nodes[b]['translation']==list(p) and nodes[a]['translation']==[0,0,-6]
        for c,i,n,expected in [(chin,a,29,-.72*np.sin(2*phase)**4),(head,b,84,-.24*np.sin(phase)**2)]:
            kids = nodes[i]['children']
            assert len(kids)==n+(i==b)
            moved.update(kids[:n])
            assert c['target']['path']=='rotation'
            sampler = anim['samplers'][c['sampler']]
            np.testing.assert_allclose(data(sampler['input']).ravel(),t)
            q = data(sampler['output'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            assert not q[:,1:3].any()
            np.testing.assert_allclose(2*np.arctan2(q[:,0],q[:,3]),expected,atol=1e-7)
    assert len(moved)==1695 and moved.isdisjoint(roots)
