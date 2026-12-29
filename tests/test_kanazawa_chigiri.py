import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_chigiri import SITES, mast, collar, moving, members
from core.architecture.timber_monuments import builder
from scripts import kanazawa_chigiri_plates as plates


def fit(parts,f):
    left,right,front,back,pin,guide = parts
    for mesh in parts:
        assert mesh.is_volume and mesh.body_count==1
    for jaw,s in [(left,-1),(right,1)]:
        for key,k in [(front,-1),(back,1)]:
            for x,y,d in product((0,.21,.42),(14.5,15.5),(-1,1)):
                point = [s*x,y,k*.55+d*(.08+f*x/.42)]
                for m in (jaw,key):
                    assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
        assert jaw.volume==pytest.approx(.84*1.68-.21*.42-.63*.04-.84*(.16+f))
    assert front.volume+back.volume==pytest.approx(1.68*(.16+f))
    np.testing.assert_allclose(pin.bounds,[[-1,14.9,-.1],[1,15.1,.1]])
    for x,y,z in product((-.2,.2),(10.9,15.1),(-.1,.1)):
        assert np.linalg.norm(guide.vertices-[x,y,z],axis=1).min()<1e-8
    assert guide.volume==pytest.approx(3.2-.08*4.2)


def stock(f):
    return [m for _,m in collar(f)]+[mast()]


@pytest.mark.parametrize('i,d',list(product(range(6),range(3))))
def test_damage(i,d):
    parts = stock(.09)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.09)


@pytest.mark.parametrize('f',[.05,.09,.12])
def test_stock(f):
    fit(stock(f),f)


def test_motion(tmp_path,monkeypatch):
    assert builder('kanazawa_chigiri') is members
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
    for j,site in enumerate(SITES):
        for k,kind in enumerate(('translation','scale')):
            channel = anim['channels'][2*j+k]
            assert channel['target']['path']==kind
            n = channel['target']['node']
            assert n in roots
            children = nodes[n]['children']
            assert len(children)==(36 if k else 89)
            moved.update(children)
            sampler = anim['samplers'][channel['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,12,577))
            v = data(sampler['output'])
            assert (v[:,[0,2]]==k).all()
            if not k:
                dy = v[:,1]
                assert dy.min()==-4 and dy.max()==dy[0]==dy[-1]==0
                pin = nodes[children[4]]
                assert '.runner.' in pin['name']
                pos = doc['meshes'][pin['mesh']]['primitives'][0]['attributes']['POSITION']
                points = data(pos)+pin['matrix'][12:15]
                np.testing.assert_allclose(points.mean(0)[[0,2]],site,atol=1e-6)
                y = points[:,1]
                assert y.min()+dy.min()>=10.89999 and y.max()+dy.max()<=15.10001
            else:
                assert nodes[n]['translation']==[0,5,0]
                for child in children:
                    rope = nodes[child]
                    assert '.stay.' in rope['name']
                    pos = doc['meshes'][rope['mesh']]['primitives'][0]['attributes']['POSITION']
                    points = data(pos)+rope['matrix'][12:15]
                    # Cylinder cap centres are extrema along the stay axis.
                    radial = points[:,[0,2]].mean(0)-site
                    axis = np.array([-4.65*radial[0]/3.675,10.63,-4.65*radial[1]/3.675])
                    h = (points@axis)/axis.dot(axis)
                    lo,hi = [points[abs(h-a)<1e-5].mean(0) for a in (h.min(),h.max())]
                    assert abs(lo[1])<1e-5
                    np.testing.assert_allclose(hi[1]*v[:,1],10.63+dy,atol=2e-6)
    assert len(moved)==1750 and moved.isdisjoint(roots)
