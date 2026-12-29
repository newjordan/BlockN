import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import nagoya_hayashi as fleet
from core.architecture.timber_monuments import builder
from scripts import nagoya_hayashi_plates as plates


def stock(r):
    return [dict(fleet.seat(r))['pin'],dict(fleet.seat(r))['bearing'],
            dict(fleet.lever(True,r))['crank'],dict(fleet.lever(True,r))['peg'],
            dict(fleet.link(r))['link'],dict(fleet.lever(False,r))['rocker']]


def fit(parts,r):
    for m,(xs,z,h,bore) in zip(parts,[([0],.11,.21,False),([0],.22,.08,True),
            ([0,.4],0,.08,True),([.4],-.105,.205,False),([0,1.55],-.21,.08,True),([0,1.2],0,.08,True)]):
        for x,s,t in product(xs,[-1,1],[-1,1]):
            target = [x+s*(r+.003*bore),0,z+t*h]
            assert np.linalg.norm(m.vertices-target,axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(6),range(3))))
def test_damage(n,d):
    parts = stock(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_stock(r):
    parts = stock(r)
    fit(parts,r)
    assert all(m.is_volume for m in parts)
    assert [m.euler_number for m in parts]==[2,0,-2,2,-2,-2]
    assert r<(r+.003)*np.cos(np.pi/48)
    assert max(m.bounds[1,1] for role,m in fleet.dais() if role=='hide')==pytest.approx(fleet.SKIN)
    head = dict(fleet.lever(False))['mallet']
    assert (head.vertices[:,:2]@[np.sin(fleet.LOW),np.cos(fleet.LOW)]).min()==pytest.approx(fleet.SKIN)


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
    assert len(anim['channels'])==8*len(fleet.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==40*len(fleet.SITES)
    groups = iter(tracks.values())
    def direction(track,initial):
        q = track['rotation']
        angle = initial+2*np.arctan2(q[:,2],q[:,3])
        return np.column_stack((np.cos(angle),np.sin(angle),0*angle))
    for j,site in enumerate(fleet.SITES):
        for h in range(2):
            crank,link,rocker = next(groups),next(groups),next(groups)
            base = np.add(site,[0,0,h-.5])
            np.testing.assert_allclose(rocker['origin'],base)
            np.testing.assert_allclose(crank['origin'],base-[1.8,0,0])
            t = np.arange(601)/60
            a = fleet.START+np.pi*(2*t+h+j/5)
            p = crank['origin']+.4*direction(crank,a[0])
            np.testing.assert_allclose(p,link['translation'],atol=3e-6,rtol=0)
            np.testing.assert_allclose(p[:,1],base[1]+.4*np.sin(a),atol=1e-7)
            x,y,_ = p[0]-base
            d = np.hypot(x,y)
            u = np.arctan2(y,x)-np.arccos((d*d+1.2**2-1.55**2)/(2*d*1.2))
            v = direction(rocker,u)
            b = np.arctan2(1.2*np.sin(u)-y,1.2*np.cos(u)-x)
            np.testing.assert_allclose(link['translation']+1.55*direction(link,b),base+1.2*v,atol=4e-6,rtol=0)
            clearance = -2.25*v[:,0]-.18-fleet.SKIN
            assert clearance.min()>-1e-6 and clearance.max()>1.28
            strikes = np.flatnonzero(clearance[:600]<1e-6)
            np.testing.assert_array_equal(strikes,np.arange((-30*h-6*j)%60,600,60))
            assert np.hypot(2.25*v[strikes,1]-2.18,.5).max()<1.25


def test_export(tmp_path):
    assert builder('nagoya_hayashi') is fleet.members and len(fleet.SITES)==15
    path = tmp_path/'hayashi.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',fleet.moving)
        plates.build(path)
    check(path)
