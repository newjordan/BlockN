from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.ojiya_sarashi import fork, members, moving, H, D
from core.architecture.timber_monuments import builder
from scripts import ojiya_sarashi_plates as plates


def fit(parts,w):
    root,left,right,peg,socket = parts
    for s,horn in ((-1,left),(1,right)):
        for m,edges in ((root,(.435,.725,.8)),(horn,(.435,.725)),(peg,(1,))):
            for z in edges:
                for x in (-w,w):
                    for y in (.94-w,.94+w):
                        assert np.linalg.norm(m.vertices-[x,y,s*z],axis=1).min()<1e-9
        assert horn.bounds[int(s<0),2]==pytest.approx(socket.bounds[int(s>0),2])
    np.testing.assert_allclose(socket.bounds,[[-.25,1.34,-.36],[.25,2.06,.36]])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in fork()]
    fit(parts,.07)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.07)


@pytest.mark.parametrize('w',[.04,.07,.09])
def test_stock(w):
    parts = [m for r,m in fork(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(.5*(1.34*1.6+2*.44*.8)+.4*(2*w)**2)


def test_fields():
    assert builder('ojiya_sarashi') is members
    counts = Counter(r for r,m in members())
    assert counts['socket']==counts['root']==counts['peg']==64 and counts['horn']==128
    assert counts['web']==16 and counts['bolt']==32 and counts['bleach']==2400


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'reels.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    tracks = {}
    for ch in anim['channels']:
        target = ch['target']
        assert 'matrix' not in doc['nodes'][target['node']]
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,12,577))
        tracks[target['node'],target['path']] = data(sampler['output'])
    assert len(tracks)==112
    parents = [n for n,k in tracks if k=='rotation']
    assert len(parents)==48
    def angle(n):
        q = tracks[n,'rotation']
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        return 2*np.unwrap(np.arctan2(q[:,0],q[:,3]))
    for u,v,p in np.reshape(parents,(-1,3)):
        radii = []
        for n in (u,v):
            bolt = doc['nodes'][n]['children'][-1]
            child = doc['nodes'][bolt]
            prim, = doc['meshes'][child['mesh']]['primitives']
            base = data(prim['attributes']['POSITION'])+child['translation']
            delta = data(prim['targets'][0]['POSITION'])
            assert np.allclose(delta[:,0],0)
            r = np.linalg.norm(base[:,1:],axis=1)
            inner = r<.4
            assert inner.sum()==96 and np.allclose(delta[inner],0)
            moved = base[~inner,1:]+tracks[bolt,'weights'][:,None]*delta[~inner,1:]
            radius = np.linalg.norm(moved,axis=2)
            assert np.ptp(radius,axis=1).max()<1e-6
            radii.append(radius[:,0])
            theta = angle(n)
            assert theta[288]==pytest.approx(39.2*np.pi)
            assert theta[-1]==pytest.approx(0,abs=1e-6)
        a,b = radii
        np.testing.assert_allclose(a*a+b*b,.92**2+.43**2,atol=4e-7)
        np.testing.assert_allclose(np.diff(angle(u))*(a[:-1]+a[1:]),np.diff(angle(v))*(b[:-1]+b[1:]),atol=1e-6)
        _,y,z = tracks[p,'translation'].T
        t = angle(p)
        half = tracks[p,'scale'][:,2]*np.sqrt(64-.49**2)/2
        for s,r in ((-1,a),(1,b)):
            np.testing.assert_allclose(y-s*half*np.sin(t),H+r*np.cos(t),atol=5e-7)
            np.testing.assert_allclose(z+s*half*np.cos(t),s*D+r*np.sin(t),atol=5e-7)
