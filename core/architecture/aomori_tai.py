"""Aomori sea procession study: six folding sea-bream lantern barges. Y up, metres."""
from math import pi, tau, sin, cos, sqrt
import trimesh
from .kigumi import block
from .nagasaki_jaodori import eye
from .woolhall import cut_stock


BENTS = range(-24,25,3)
FLOATS = (-8,-4,0,4,8)


def cradle():
    # Comb cuts leave opposing half-depth lands at every crossing.
    for z in FLOATS:
        yield 'runner',cut_stock([-26,*(x+d for x in BENTS for d in (-.4,.4)),26],
            [-1.32,-.92,-.52],[z-.5,z+.5],lambda i,j,k: not (i%2 and j))
        for x in range(-26,26):
            for j in range(6):
                m = block(x,x+1,-3.72+j*.4,-3.32+j*.4,-1,1)
                for p in m.vertices:
                    p[2] = z+p[2]*(1.6-.14*(p[1]+1.32)**2)*(1-.025*max(0,abs(p[0])-21)**2)
                yield 'float',m
    for x in BENTS:
        yield 'baulk',cut_stock([x-.4,x+.4],[-1.32,-.92,-.52],
            [-10,*(z+d for z in FLOATS for d in (-.5,.5)),10],lambda i,j,k:j or not k%2)


def spin(a):
    return trimesh.transformations.rotation_matrix(-a,[0,0,1])


def step(a):
    """Lift the transverse wedge before tipping the central leaf toward +X."""
    if not 0<=a<=pi/5:
        raise ValueError('outside display arc')
    def draw(m):
        for p in m.vertices:
            if abs(p[1]-1.66)<1e-8:
                p[1] += .052*p[2]
        return m
    def pierced(w,b,t,l,r):
        return draw(cut_stock([-w,-.16,.16,w],[b,1.37,1.66,t],[l,r],
                              lambda i,j,k:(i,j)!=(1,1)))
    for s in (-1,1):
        z = s*.48
        yield 'lug',eye(1,-pi/2,z-.16,z+.16)
        yield 'foot',block(-.4,.4,-2,-.85,z-.16,z+.16)
        yield 'standard',pierced(.68,-2,2.1,s*.91-.27,s*.91+.27)
    yield 'pivot',trimesh.creation.cylinder(.15,1.28,sections=32)
    yield 'leaf',eye(1,pi/2-a,-.31,.31)
    yield 'heel',pierced(.4,.85,2.5,-.31,.31).apply_transform(spin(a))
    if a==0:
        yield 'lock',draw(block(-.16,.16,1.37,1.66,-1.56,1.56))


def radius(x):
    return 5*sqrt(1-(x/10)**2) if x<=9 else 2.18+.68*(x-9)


def lantern(color):
    yield 'mast',block(-.4,.4,2.5,12,-.31,.31)
    yield 'spine',block(-9.75,14.1,16.8,17.2,-.25,.25)
    yield 'king',block(-.24,.24,12,16.8,-.24,.24)
    # Circumferential bamboo hoops and paper gores converge to a flat forked tail.
    for i in range(-39,60):
        for j in range(40):
            def skin(l,r,depth,outer=0):
                m = block(l,r,-depth,outer,j,j+1)
                for p in m.vertices:
                    x,d,q = p
                    a = tau*q/40
                    p[1] = 17+(radius(x)+d)*cos(a)
                    p[2] = (radius(x)+d)*sin(a)*(.72-.065*min(3,max(0,x-9)))
                    if x>10:
                        p[0] -= (x-10)*.4*sin(a)**2
                return m
            role = ('ink' if i==-24 else 'cream' if 14<=j<26 else
                    'gold' if i>36 or (i+int(2*cos(j*pi/4)))%12<2 else color)
            yield role,skin(i/4,(i+1)/4,.06)
            if i%4==0:
                yield 'bamboo',skin(i/4,i/4+.09,.18,-.06)
        if i%4==0:
            x = i/4
            yield 'rib',block(x,x+.09,17.2,17+radius(x)-.14,-.05,.05)
    for s in (-1,1):
        for role,r,d in [('cream',1.22,2.45),('ink',.84,2.88),('gold',.31,3.31)]:
            yield role,trimesh.creation.cylinder(r,.43,sections=32).apply_translation([-7,18,s*d])
    for i in range(-16,28):
        x = i/4
        yield 'fin',block(x,x+.25,17+radius(x)-.15,17+radius(x)+2.6-.22*(i%5),-.09,.09)


def barge(a,color):
    yield from cradle()
    for j in range(-20,20):
        z = j*.5
        yield 'joist',block(-25,25,-.52,-.2,z+.17,z+.33)
        for i in range(-8,8):
            yield 'board',block(i*3,i*3+3,-.2,0,z,z+.497)
    for s in (-1,1):
        z = s*9.5
        for x in BENTS:
            yield 'post',block(x-.12,x+.12,0,2.7,z-.12,z+.12)
        for h in (.5,1,2.7):
            yield 'rail',block(-24.5,24.5,h,h+.14,z-.09,z+.09)
        for j in range(-48,48):
            x = j*.5+.25
            for k,w in enumerate((.13,.2,.23,.2,.13)):
                yield ('red' if j%2 else 'cream'),block(x-w,x+w,1.7+k*.2,1.9+k*.2,z-w,z+w)
    for role,m in step(a):
        yield role,m.apply_translation([-3,2,0])
    for role,m in lantern(color):
        yield role,m.apply_transform(spin(a)).apply_translation([-3,2,0])


def members():
    for i,a in enumerate((0,0,24,36,12,0)):
        for role,m in barge(a*pi/180,('red','azure','jade')[i%3]):
            yield role,m.apply_translation([(i%3-1)*54+10*(i//3),0,33*(i//3)])
