"""Hardanger boatwrights' festival palace. Imagined launch locks; metres Y up."""
import trimesh
from .akita import rod
from .garan import place, slope
from .kigumi import block


def lock():
    """Rail socket, shouldered dog and transverse falling tusk. Local downhill +Z."""
    for a,b in ((-.4,-.15),(.15,.4)):
        yield 'rail',block(a,b,-.5,0,-1,1)
    for a,b in ((-1,.15),(.55,1)):
        yield 'rail',block(-.15,.15,-.5,0,a,b)
    yield 'dog',block(-.38,.38,0,.72,0,.7)
    yield 'neck',block(-.15,.15,-.5,0,.15,.55)
    for a,b in ((.15,.26),(.44,.55)):
        yield 'ear',block(-.15,.15,-.92,-.5,a,b)
    for role,width,low,high in [('heel',.15,-.92,-.72),('tusk',.76,-.72,-.5)]:
        m = block(-width,width,low,high,.26,.44)
        v = m.vertices
        v[:,1] += (abs(v[:,1]+.72)<1e-6)*v[:,0]*.15
        yield role,m


def ship():
    for x in (-1.5,1.5):
        yield 'runner',block(x-.35,x+.35,0,.48,-32,0)
    for z in range(-31,0,2):
        yield 'cradle',block(-4,4,.48,.88,z-.2,z+.2)
        for s in (-1,1):
            yield 'shore',rod((s*3.7,.88,z),(s*2.4*(1-((z+16)/18)**2),2.3+3*((z+16)/18)**4,z),.14)
    yield 'keel',block(-.24,.24,.88,1.26,-32,0)
    def point(s,i,z):
        u,t = (z+16)/18,i/12
        return (s*(.16+3.6*(2*t-t*t)*(1-u*u)),1.18+3.8*t+3*u**4,z)
    for s in (-1,1):
        for z in range(-34,2):
            for i in range(12):
                m = block(0,1,0,1,z,z+1)
                for v in m.vertices:
                    x,y,w = point(s,i+v[1],v[2])
                    v[:] = x+(v[0]-.5)*.15,y,w
                yield ('gold' if i==11 else 'hull' if i%2 else 'tar'),m
                if z%2==0:
                    yield 'rib',rod(point(s,i,z),point(s,i+1,z),.105)
    for z in (-34,2):
        yield 'stem',block(-.17,.17,4.12,9.6,z-.14,z+.14)


def slip(travel=0, locked=True):
    if travel and locked:
        raise ValueError('remove dogs before launch')
    for x in (-1.5,1.5):
        for role,m in lock():
            if locked or role=='rail':
                yield role,m.apply_translation([x,0,0])
        for a,b in ((-54,-1),(1,24)):
            yield 'rail',block(x-.4,x+.4,-.5,0,a,b)
    for z in range(-53,24,2):
        yield 'sleeper',block(-5,5,-.85,-.5,z-.16,z+.16)
        for x in (-4,4):
            yield 'pile',block(x-.24,x+.24,-10,-.85,z-.24,z+.24)
    yield from place(ship(),0,travel)


def hall(h):
    for z in range(-40,13,4):
        for s in (-1,1):
            x = s*7
            yield 'mast',rod((x,-9,z),(x,h,z),.35)
            yield 'knee',rod((x,h-5,z),(s*3,h,z),.23)
            yield 'blade',rod((s*7,h,z),(-s*2,h+10,z),.22)
            yield 'rafter',rod((s*9,h-2,z),(0,h+12,z),.26)
            yield 'brace',rod((s*2,h+9,z),(0,h+12,z),.16)
            if z<12:
                yield 'cross',rod((x,h-6,z),(x,h-2,z+4),.13)
        yield 'tie',block(-8,8,h,h+.4,z-.2,z+.2)
    for s in (-1,1):
        x = s*7
        for j in range(130):
            z = -40+j*.4
            yield 'board',block(x-2,x+2,2,2.3,z,z+.394)
            yield 'pale',block(x-.08,x+.08,h-2,h,z,z+.16)
        for i in range(24):
            a,b = sorted((s*i*.375,s*(i+1)*.375))
            for j in range(140):
                z = -42+j*.4
                yield slope('shake' if (i+j)%3 else 'slate',a,b,z,z+.396,
                            lambda x,z:h+12.27-14*abs(x)/9,.13)
        yield 'fascia',block(x-.2,x+.2,h-.2,h,-42,14)
        for z in (-42,14):
            yield 'barge',rod((s*9,h-2,z),(-s*1.5,h+14.33,z),.34)
            yield 'gold',rod((-s*1.5,h+14.33,z),(-s*1.8,h+15.6,z),.29)
    yield 'ridge',block(-.32,.32,h+12,h+12.7,-42,14)


def members():
    tilt = trimesh.transformations.rotation_matrix(.115,[1,0,0])
    for i in range(-2,3):
        yield from place(hall(22-4*abs(i)),20*i,0)
        for role,m in slip():
            yield role,m.apply_transform(tilt).apply_translation([20*i,0,10])
    for x in range(-49,49):
        yield 'quay',block(x,x+.99,2,2.3,-49,-40)
        if x%3==0:
            yield 'pile',block(x,x+.5,-9,2,-48,-47.5)
