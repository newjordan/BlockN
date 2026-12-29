import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kurashiki_ai import portal, members, spindle, textile, STATIONS
from core.architecture.timber_monuments import builder
from scripts import kurashiki_ai_plates as plates


def fit(parts,t):
    for s,post,key in [(-1,*parts[:2]),(1,*parts[2:4])]:
        for z,y,x in product([-.3,.3],[17,18],[3.5,4.5]):
            for m in post,parts[-1]:
                assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8
        for m,d in [(key,.95),(parts[-1],.3)]:
            for z,y in product([-d,d],[17.25,17.75]):
                for x in (4.5,4.9-t*z):
                    assert np.linalg.norm(m.vertices-[s*x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('piece,axis',list(product(range(5),range(3))))
def test_damage(piece,axis):
    parts = [m for r,m in portal()]
    fit(parts,.12)
    parts[piece].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('t',[.06,.12,.18])
def test_stock(t):
    parts = [m for r,m in portal(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*(19.5-.16-.6)+11.2*.6+2*.4*.5*1.3)


def test_clearance():
    assert builder('kurashiki_ai') is members
    for r,m in spindle():
        x,y,z = m.vertices.T
        radius = np.hypot(y-15,z)
        if r=='shaft':
            assert radius.max()<.2
        if r=='gold':
            assert radius.max()<.8 and x.min()>4.5
    for r,m in textile():
        x,y,z = m.vertices.T
        assert abs(x).max()<2.9 and y.min()>0 and y.max()+7<14.5
        assert abs(z-.5).max()<.1


def test_animation(tmp_path,monkeypatch):
    def sample():
        for _ in STATIONS:
            yield from spindle()
            yield from [('line',m) for r,m in list(spindle())[:2]]
            yield next(textile())
    monkeypatch.setattr(plates,'members',sample)
    path = tmp_path/'ai.glb'
    plates.build(path)
    check(path,1)


def check(path,count=481):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==81
    for i,ch in enumerate(anim['channels']):
        target = ch['target']
        j,k = divmod(i,3)
        node = doc['nodes'][target['node']]
        assert len(node['children'])==[11,2,count][k]
        assert target['path']==['rotation','scale','translation'][k]
        for name in ('input','output'):
            acc = doc['accessors'][anim['samplers'][ch['sampler']][name]]
            view = doc['bufferViews'][acc['bufferView']]
            q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1)
            if name=='input':
                assert np.allclose(q[:,0],np.arange(577)/24)
        assert np.allclose(node[target['path']],q[0])
        if k==0:
            assert np.allclose(np.linalg.norm(q,axis=1),1)
            wound = -np.unwrap(np.arctan2(q[:,0],q[:,3]).astype(float))
            wound += round((3.5*(1-np.cos(j*2*np.pi/9))-wound[0])/(2*np.pi))*2*np.pi
        elif k==1:
            assert np.allclose(8*(1-q[:,1]),wound,atol=1e-6)
        else:
            assert np.allclose(q[:,1],wound,atol=1e-6)
            assert np.allclose(wound,3.5*(1-np.cos(np.arange(577)*np.pi/288+j*2*np.pi/9)),atol=1e-6)
