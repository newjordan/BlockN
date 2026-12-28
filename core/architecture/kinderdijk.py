"""Kinderdijk-inspired polder court, metres Y up. Ideal rolling, faceted stock."""
from math import sin, cos, tau, sqrt
from .akita import rod
from .awa_ningyo import polar
from .garan import place
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock

PITCH = tau/24
TAPER = .06


def curb(i, side, yaw=0):
    """Complementary stepped scarves. Outer back flat; running face conical."""
    a = i*PITCH+(yaw if side>0 else 0)
    m = cut_stock([4.4,5.6],[0,.5,1],[a+j*PITCH/8 for j in range(11)],
                  lambda r,h,k: (k>=2 if h else k<8))
    for p in m.vertices:
        r,t,u = p
        p[:] = polar(r,24+side*((1-t)*TAPER*r+t),u)
    if side<0:
        m.invert()
    return m


def roller(a,spin=0):
    m = rod((4.55,0,0),(5.45,0,0),1)
    for p in m.vertices:
        r,y,z = p
        h = r*TAPER*(y*cos(spin)-z*sin(spin))
        d = r*TAPER*(y*sin(spin)+z*cos(spin))
        p[:] = r*cos(a)-d*sin(a),24+h,r*sin(a)+d*cos(a)
    return m


def bearing(yaw):
    for i in range(24):
        yield 'bed' if i%2 else 'lap',curb(i,-1)
        yield 'runner' if i%2 else 'scarf',curb(i,1,yaw)
        yield 'cone',roller((i+.125)*PITCH+yaw/2,yaw/(2*TAPER))


def sails(phase):
    yield 'shaft',rod((0,27,-5),(0,27,9),.42)
    yield 'boss',rod((0,27,8),(0,27,9.2),.94)
    for i in range(4):
        a = phase+i*tau/4
        def pt(r,d,z=8.4):
            return r*cos(a)-d*sin(a),27+r*sin(a)+d*cos(a),z
        yield 'stock',rod(pt(0,0),pt(17,0),.23)
        for j in range(29):
            r = 3+j*.5
            yield 'rib',rod(pt(r,-.55),pt(r,2.55),.065)
            if j<21:
                m = block(r,r+.5,0,2.4,8.43,8.47)
                for p in m.vertices:
                    p[:] = pt(*p)
                yield 'linen' if j>1 else 'stripe',m
        for j in range(1,6):
            yield 'rail',rod(pt(3,j*.48),pt(17,j*.48),.055)


def bonnet(phase):
    yield from sails(phase)
    for i in range(64):
        a,b = i*tau/64,(i+1)*tau/64
        yield 'rim',sector(4.3,6,25,.45,a,b)
        if i%4==0:
            yield 'post',rod(polar(5,25.45,a),polar(5,29,a),.21)
            yield 'queen',rod(polar(5,29,a),polar(5,31.72,a),.18)
            yield 'brace',rod(polar(5,29,a),polar(3,32.6,a),.15)
            yield 'tie',rod(polar(5,29,a),polar(.2,29,a),.19)
        for j in range(16):
            r = .2+j*.4
            def roof(x):
                return 29.2+4*sqrt(1-(x/6.65)**2)
            yield 'kawara',sector(r,r+.4,roof(r),.16,a,b,(roof(r+.4)-roof(r))/.4)
            if i%4==0:
                yield 'rib',rod(polar(r,roof(r)-.12,a),polar(r+.4,roof(r+.4)-.12,a),.14)
    yield 'boss',rod((0,29,0),(0,34,0),.31)
    for z in (-4,4):
        yield 'tie',block(-3.5,3.5,26,26.58,z-.25,z+.25)
        for x in (-3,3):
            yield 'post',block(x-.25,x+.25,25.45,26,z-.25,z+.25)


def mill(yaw,phase):
    yield from bearing(yaw)
    for role,m in bonnet(phase):
        v = m.vertices
        v[:,0],v[:,2] = v[:,0]*cos(yaw)-v[:,2]*sin(yaw),v[:,2]*cos(yaw)+v[:,0]*sin(yaw)
        yield role,m
    for i in range(64):
        a,b = i*tau/64,(i+1)*tau/64
        yield 'deck',sector(6,11,7,.38,a,b)
        yield 'rail',sector(10.8,11,8.65,.16,a,b)
        if not i%2:
            yield 'rail',rod(polar(10.9,7.38,a),polar(10.9,8.65,a),.09)
            yield 'knee',rod(polar(7.55,3,a),polar(10.75,7,a),.17)
        for k in range(4):
            r,h = 8-.75*k,5.75*k
            yield 'ring',sector(r-1.35,r-.15,h+5.25,.5,a,b)
            if i%4==0:
                yield 'mast',rod(polar(r,h,a),polar(r-.75,h+5.25,a),.32)
                yield 'brace',rod(polar(r,h,a),polar(r-.75,h+5.25,a+tau/16),.16)
            for j in range(8):
                d = r+.32-.75*j/8
                if i%8 in (3,4) and j in (3,4,5):
                    continue
                m = sector(d,d+.16,h+j*.65,.65,a,b)
                m.vertices[:,[0,2]] *= (1-(m.vertices[:,1:2]-h-j*.65)*.75/(5.2*d))
                yield 'fascia' if j==7 else 'reed',m
            for j in range(4):
                yield 'board',sector(1+j*(r-1.75)/4,1+(j+1)*(r-1.75)/4,h+5,.25,a,b)
    yield 'drive',rod((0,0,0),(0,27,0),.49)


def members():
    yield 'water',block(-105,105,-.5,-.2,-45,45)
    for s in (-1,1):
        yield 'bank',block(-105,105,-.2,0,s*20-11,s*20+11)
        for i in range(4):
            yield from place(mill(s*(i-1.5)*.17,.3+i*.37),s*(24+i*24),(-1)**i*20)
    yield 'bank',block(-10,10,-.2,0,-10,10)
    yield from mill(0,.77)
