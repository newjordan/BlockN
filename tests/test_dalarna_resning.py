from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.dalarna_resning import heel, tree, members
from core.architecture.timber_monuments import builder
from scripts import dalarna_resning_plates as plates


def fit(back,front,lower,upper,stem):
    def edge(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for shell,s in [(back,-1),(front,1)]:
        for key,c in [(lower,-.62),(upper,.62)]:
            for d in (-1,1):
                for z,width in [(0,.09),(s*.23,.155)]:
                    for m,x in [(key,.79),(shell,.65)]:
                        edge(m,[d*x,c+d*width,z])
        for x in (-.24,.24):
            for m in (shell,stem):
                edge(m,[x,.86,s*.23])
                edge(m,[x,1.24,s*.23])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in heel()]
    fit(*parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*parts)


def test_stock():
    parts = [m for _,m in heel()]
    assert all(m.is_volume for m in parts)
    extra = 2*.28*.46*(.09+.155)
    assert sum(m.volume for m in parts)==pytest.approx(1.3*(2.24*1.16-.64**2)+extra)


def test_green():
    assert builder('dalarna_resning') is members
    c = Counter(r for r,m in members())
    assert c['ridge']==5 and c['mast']==260 and c['tie']==65
    assert c['bow']==30 and c['arbor']==15 and c['eye']==30
    assert c['cream']+c['red']+c['slate']==17920


def test_lowering(tmp_path,monkeypatch):
    def pair():
        for x in (-10,0):
            for role,m in tree(39):
                yield role,m.apply_translation([x,3,6])
    monkeypatch.setattr(plates,'members',pair)
    path = tmp_path/'pair.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    assert len(anim['channels'])==2
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        assert parent['translation']==pytest.approx([10*i-10,3,6])
        roles = Counter(doc['nodes'][j]['name'].split('.')[1] for j in parent['children'])
        assert roles['journal']==2 and not roles['eye'] and roles['birch']==1
        s = anim['samplers'][ch['sampler']]
        q = read(s['output']).reshape(193,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(193))
        assert not q[:,1:3].any()
        angle = 2*np.arctan2(q[:,0],q[:,3])
        t = read(s['input']).astype(float)
        assert angle==pytest.approx(-.7*(1-np.cos(np.pi*t/6)),abs=1e-6)
        assert roles['bow']==2 and roles['flower']==24
        # The rotating pin fits inside the inscribed circle of the fixed eye.
        for node in parent['children']:
            n = doc['nodes'][node]
            if '.journal.' not in n['name']:
                continue
            mesh = doc['meshes'][n['mesh']]['primitives'][0]
            pts = read(mesh['attributes']['POSITION']).reshape(-1,3)+n['matrix'][12:15]
            y,z = pts[:,1:].T
            a = angle[:,None]
            radius = np.hypot(y*np.cos(a)-z*np.sin(a),z*np.cos(a)+y*np.sin(a))
            assert radius.max()<.30*np.cos(np.pi/48)
