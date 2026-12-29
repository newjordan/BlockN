import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.awa_amigasa import split, hoop, crown, moving, members, SITES
from core.architecture.timber_monuments import builder
from scripts import awa_amigasa_plates as plates


def test_nested(tmp_path,monkeypatch):
    assert builder('awa_amigasa') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==28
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
        hat,frame = anim['channels'][2*j:2*j+2]
        a,b = [c['target']['node'] for c in (hat,frame)]
        assert b in roots and a not in roots and nodes[b]['children'][-1]==a
        assert nodes[b]['translation']==list(p) and nodes[a]['translation']==[0,0,0]
        for c,i,n,expected in [(hat,a,679,.22*np.sin(2*phase)),(frame,b,26,.36*np.cos(phase))]:
            kids = nodes[i]['children']
            assert len(kids)==n+(i==b)
            moved.update(kids[:n])
            assert c['target']['path']=='rotation'
            sampler = anim['samplers'][c['sampler']]
            np.testing.assert_allclose(data(sampler['input']).ravel(),t)
            q = data(sampler['output'])
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
            axis = 2 if i==a else 0
            assert not q[:,[1,2-axis]].any()
            np.testing.assert_allclose(2*np.arctan2(q[:,axis],q[:,3]),expected,atol=1e-7)
    assert len(moved)==9870 and moved.isdisjoint(roots)


def fit(parts,r):
    for s,batch in zip((-1,1),(parts[:13],parts[13:])):
        stile,pivot,keeper,bed,lid,*bands = batch
        np.testing.assert_allclose(stile.bounds,[[2.2*s-.4,-.5,-2.6],[2.2*s+.4,.5,2.6]])
        for m,x in [(pivot,3.275),(keeper,3.76)]:
            np.testing.assert_allclose(m.bounds.mean(0),[s*x,0,0],atol=1e-10)
            radii = np.linalg.norm(m.vertices[:,1:],axis=1)
            assert (radii.max() if m is pivot else radii.min())==pytest.approx(r)
        for m,d in [(bed,-1),(lid,1)]:
            x,y,z = m.vertices.T
            assert (y*d>=0).all()
            np.testing.assert_allclose(abs(z-s*2.2),.4)
            np.testing.assert_allclose(np.sort(np.hypot(x,y))[:50],r+.006)
        for j,m in enumerate(bands):
            dy,dz = [(0,-.44),(0,.44),(-.55,0),(.55,0)][j%4]
            np.testing.assert_allclose(m.bounds.mean(0),[1.62*(-1 if j<4 else 1),dy,2.2*s+dz],atol=1e-10)


@pytest.mark.parametrize('i,d',list(product(range(26),range(3))))
def test_damage(i,d):
    parts = [m for _,m in hoop()]
    fit(parts,.18)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.18)


@pytest.mark.parametrize('r',[.16,.18,.21])
def test_bearings(r):
    fit([m for _,m in hoop(r)],r)
    for span in (.5,1.8):
        halves = [m for _,m in split(span,r)]
        assert all(m.is_volume for m in halves)
        assert sum(m.volume for m in halves)==pytest.approx(.8*(2*span-24*(r+.006)**2*np.sin(np.pi/24)))
    assert (r+.006)*np.cos(np.pi/48)>r


def test_roll_clearance():
    v = np.vstack([m.vertices for role,m in crown() if role in ('straw','indigo','amber','silk')])
    assert (v[:,1]*np.cos(.22)-abs(v[:,0])*np.sin(.22)).min()>.6
    assert abs(v[:,0]).max()+v[:,1].max()*.22<6
