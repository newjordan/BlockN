import numpy as np
from core.architecture.stave import members, stave_frame, stave_portal, stave_roofs
from core.architecture.timber_monuments import builder


def test_drift_fit():
    parts = dict(stave_frame(2))
    blades = [m for r,m in stave_frame(2) if r=='scissor']
    def fits(pin):
        for blade in blades:
            assert blade.euler_number == 0 and blade.is_volume
            rim = blade.vertices[np.abs(blade.vertices[:,0])<.1]
            if not np.allclose(abs(rim[:,:2]-pin.centroid[:2]),pin.extents[:2]/2):
                return False
        return True
    pin = parts['pin']
    assert len(blades)==2 and fits(pin)
    assert not fits(pin.apply_translation([0,.1,0]))


def test_mast_seats():
    assert builder('stave') is members
    frame = [(r,m.bounds) for r,m in stave_frame(2)]
    def seated(parts):
        return all(any(role=='pad' and np.isclose(b[1,1],a[0,1]) and
                       np.all(b[0,::2]<=a[0,::2]) and np.all(b[1,::2]>=a[1,::2])
                       for role,b in parts) for r,a in parts if r=='mast')
    assert seated(frame) and not seated(frame[1:])


def test_course_coverage():
    course = [m.bounds[:,2] for r,m in stave_roofs() if r in ('tar','pitch','pine')
              and 0<m.bounds[1,0]<.21]
    def closed(rows):
        a,b = np.array(rows).T
        return a[0]==-19 and b[-1]==19 and np.allclose(a[1:],b[:-1])
    assert closed(course) and not closed(course[:12]+course[13:])


def test_portal_clearance():
    def clear(stock):
        return all(m.bounds[0,1]>=5 or m.bounds[0,0]>=1.5 or m.bounds[1,0]<=-1.5 for m in stock)
    parts = [m for _,m in stave_portal(-18)]
    assert clear(parts)
    parts[0].apply_translation([.6,0,0])
    assert not clear(parts)
