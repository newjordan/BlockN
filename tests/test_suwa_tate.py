import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.suwa_tate import members, pillar, cradle, motion, SITES
from core.architecture.timber_monuments import builder
from scripts import suwa_tate_plates as plates


def fit(parts):
    fir,axle,left,stop_l,right,stop_r,*supports = parts
    def seat(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,j,stop,b,foot in [(-1,left,stop_l,*supports[:2]),(1,right,stop_r,*supports[2:])]:
        for sign in (-1,1):
            seat(fir,(s*.75,.25,sign*.25))
            seat(axle,(s*1.94,.25,sign*.25))
            seat(stop,(s*1.61,.25,sign*.25))
            for x in (.8,1.6):
                seat(j,(s*x,.25,sign*.25))
                seat(j,(s*x,0,sign*.444))
                seat(b,(s*x,0,sign*.45))
                for m in (b,foot):
                    seat(m,(s*x,-.85,sign*.85))


@pytest.mark.parametrize('part',range(10))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in (*list(pillar())[:6],*cradle())]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    fir,*other = [m for _,m in (*pillar(),*cradle())]
    assert all(m.is_volume and m.body_count==1 for m in [fir,*other])
    assert fir.volume==pytest.approx(16*1.5**2-2*1.5*.5**2)
    assert .444<.45*np.cos(np.pi/48) and .4<.405*np.cos(np.pi/48)
    assert builder('suwa_tate') is members
    c = Counter(r for r,m in members())
    assert c['fir']==4 and c['fulcrum']==8 and c['link']==16 and c['pile']==255


def test_raise(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'raise.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==16
    origins,angles = [],[]
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        node = doc['nodes'][ch['target']['node']]
        data = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1).astype(float)
        if ch['target']['path']=='translation':
            origins[-1] = data
            continue
        assert np.allclose(np.linalg.norm(data,axis=1),1) and not data[:,1:3].any()
        child = doc['nodes'][node['children'][0]]
        assert len(child['children'])==(29,8,6)[len(angles)%3]
        origins.append(np.array(node['translation']))
        angles.append(2*np.arctan2(data[:,0],data[:,3]))
    def delta(a):
        return np.column_stack((0*a,np.cos(a),np.sin(a)))
    for i,(x,z) in enumerate(SITES):
        base,anchor,hub = origins[i*3:i*3+3]
        a,b,c = angles[i*3:i*3+3]
        s = np.sign(z)
        assert np.array_equal(base,[x,6,z]) and np.array_equal(anchor,[x,6,z+s*8])
        start = s*np.pi/4*(1+np.cos(i*np.pi/2))
        assert np.allclose(np.ptp(a),np.pi/2)
        assert np.max(abs(base+14*delta(a+start)-hub))<4e-6
        # Reconstruct the initial elbow using perpendicular bisector geometry.
        v = hub[0]-anchor
        d = np.linalg.norm(v)
        elbow = anchor+v/2+s*np.array([0,v[2],-v[1]])*np.sqrt(81-d*d/4)/d
        def heading(p):
            return np.arctan2(p[2],p[1])
        low = anchor+9*delta(b+heading(elbow-anchor))
        high = hub+9*delta(c+heading(elbow-hub[0]))
        assert np.max(abs(low-high))<6e-6
