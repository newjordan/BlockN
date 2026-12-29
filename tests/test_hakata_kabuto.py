import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.hakata_kabuto import chassis, moving, SITES, members, POLES, BENTS
from core.architecture.timber_monuments import builder
from scripts import hakata_kabuto_plates as plates


def fit(parts,p):
    for x,m in zip(POLES,parts):
        np.testing.assert_allclose(m.bounds,[[x-.13,1.44,-4],[x+.13,2.2,4]])
        assert m.volume==pytest.approx(8*.26**2+2*.16*(.5*.24-4*p*p))
    for z,i in zip(BENTS,(4,13)):
        m = parts[i]
        np.testing.assert_allclose(m.bounds,[[-2.35,1.7,z-.22],[2.35,1.98,z+.22]])
        assert m.volume==pytest.approx(.28*(4.7*.44-4*.16*.24))
        for j,x in enumerate(POLES):
            # Match every mortise corner to the corresponding ear and slot.
            for a,b,c in product((-1,1),repeat=3):
                for mesh,pt in [(m,[x+a*.08,1.84+b*.14,z+c*.12]),
                                (parts[j],[x+a*.08,1.98+p+b*p,z+c*p])]:
                    assert np.linalg.norm(mesh.vertices-pt,axis=1).min()<1e-9
            for k in (0,1):
                key = parts[i+1+2*j+k]
                u,v,w = (key.vertices-[x,1.98+p,z]).T
                np.testing.assert_allclose(abs(u),.31)
                np.testing.assert_allclose(abs(w),p)
                assert (abs(v-u*2*p)<1e-9).sum()==4
                assert (abs(v-(2*k-1)*p)<1e-9).sum()==4
                assert key.volume==pytest.approx(.62*2*p*p)


@pytest.mark.parametrize('i,d',list(product(range(22),range(3))))
def test_damage(i,d):
    parts = [m for _,m in chassis()]
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('p',[.03,.05,.07])
def test_stock(p):
    parts = [m for _,m in chassis(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)

def test_motion(tmp_path,monkeypatch):
    assert builder('hakata_kabuto') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==21
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,site in enumerate(SITES):
        channels = anim['channels'][3*j:3*j+3]
        root,body,feet = [c['target']['node'] for c in channels]
        assert root in roots and nodes[root]['children']==[body,feet]
        assert [c['target']['path'] for c in channels]==['translation','translation','scale']
        travel,lift,scale = [data(anim['samplers'][c['sampler']]['output']) for c in channels]
        assert len(travel)==481 and np.all(np.diff(travel[:,2])<0)
        np.testing.assert_allclose(travel[0],site)
        np.testing.assert_allclose(travel[-1],np.add(site,[0,0,-18-j%4]))
        phase = (1-np.cos(np.linspace(0,np.pi,481)))/2
        np.testing.assert_allclose(lift[:,1],.09*np.sin(phase*np.pi*(20+j))**2,atol=1e-8)
        np.testing.assert_allclose(scale[:,1]*.83,.83+lift[:,1],atol=1e-7)
        for group,count in [(body,200),(feet,48)]:
            stock = nodes[group]['children']
            assert len(stock)==count
            moved.update(stock)
            for index in stock:
                node = nodes[index]
                role = node['name'].split('.')[1]
                if role not in ('happi','pole','tabi'):
                    continue
                pos = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
                y = data(pos)[:,1]+node['matrix'][13]
                if role=='pole':
                    assert y.min()==pytest.approx(1.44)
                else:
                    np.testing.assert_allclose([y.min(),y.max()],[0,.83] if role=='tabi' else [.83,1.44])
    assert len(moved)==1736 and moved.isdisjoint(roots)
