"""Awa ningyō festival triptych. Imagined sliding race, metres Y up."""
from math import sin, cos, tau
from .akita import rod
from .garan import place
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock


STEP = tau/96


def polar(r,y,a):
    return r*cos(a),y,r*sin(a)


def race(i):
    """Four facets per voussoir; one facet of overlap, pierced for a radial-sector key."""
    u = i*4*STEP
    angles = [u+j*STEP for j in (0,.34,.66,1,2,3,4,4.34,4.66,5)]
    def keep(r,h,a):
        return not (h==1 and a<3 or h==0 and a>=6 or r==1 and a in (1,7))
    m = cut_stock([5.5,5.9,6.1,6.5],[1,1.3,1.6],angles,keep)
    for p in m.vertices:
        p[:] = polar(*p)
    yield 'race' if i%2 else 'lap',m
    yield 'key',sector(5.9,6.1,.88,.72,*angles[1:3])


def puppet():
    yield 'robe',rod((0,3,0),(0,5.2,0),.56)
    yield 'obi',rod((0,4,0),(0,4.26,0),.61)
    yield 'face',rod((0,5.2,0),(0,6,0),.4)
    yield 'hair',rod((0,6,0),(0,6.23,0),.46)
    yield 'hair',rod((0,6.23,0),(0,6.55,0),.19)
    for s in (-1,1):
        yield 'hair',rod((s*.15,5.7,.33),(s*.15,5.7,.4),.049)
        elbow = (s*.95,4.65,.2)
        yield 'robe',rod((0,5,0),elbow,.26)
        yield 'obi',rod(elbow,(s*1.28,5.1+s*.6,.7),.18)
        yield 'face',rod((s*1.28,5.1+s*.6,.7),(s*1.34,5.25+s*.6,.78),.13)


def stage(angle=0):
    for i in range(24):
        yield from race(i)
        a = i*4*STEP+angle
        yield 'pier',sector(5.5,6.5,0,1,a-angle+STEP,a-angle+3*STEP)
        yield 'shoe',sector(5.68,6.32,1.6,.28,a,a+STEP)
        yield 'spoke',sector(.85,8,1.88,.7,a,a+STEP)
    yield 'hub',rod((0,1.88,0),(0,3,0),.85)
    for i in range(96):
        a = i*STEP+angle
        for j in range(12):
            r = .85+j*.6
            yield 'board' if j<11 else 'obi',sector(r,r+.6,2.58,.42,a,a+STEP)
    for x in (-4,0,4):
        for role,m in place(puppet(),x,1):
            v = m.vertices
            v[:,0],v[:,2] = v[:,0]*cos(angle)-v[:,2]*sin(angle),v[:,2]*cos(angle)+v[:,0]*sin(angle)
            yield role,m


def theatre(levels):
    yield from stage()
    for i in range(96):
        a,b = i*STEP,(i+1)*STEP
        for j in range(14):
            r = 9+j*.72
            y = 1+j*.34
            yield 'tier',sector(r,r+.72,0,y,a,b)
            if i%12 not in (0,11):
                yield 'mat',sector(r+.24,r+.71,y,.09,a,b)
        for k in range(levels):
            r,h = 20-6*k,12+7*k
            if i%4==0:
                yield 'post',rod(polar(r,0 if not k else h-7,a),polar(r,h,a),.36)
                yield 'tie',rod(polar(r+2,h,a),polar(.25,h,a),.26)
                for j in range(3):
                    yield 'arm',rod(polar(r-1,h-1+j*.34,a),polar(r+1+j*.55,h-1+j*.34,a),.2)
                yield 'knee',rod(polar(r,h-4,a),polar(r-4,h,a),.22)
            yield 'ring',sector(r-.32,r+.32,h,.55,a,b)
            if i%4==2:
                yield 'cord',rod(polar(r,h-1.6,a),polar(r,h,a),.045)
                yield 'lamp',rod(polar(r,h-2.7,a),polar(r,h-1.6,a),.39)
            inner = .2 if k==levels-1 else r-5.5
            n = round((r+3-inner)*3)
            def height(t):
                return h+.64+6.5*t*t
            for j in range(n):
                x = r+3-j*(r+3-inner)/n
                w = (r+3-inner)/n
                y,z = height(j/n),height((j+1)/n)
                yield 'cap' if i%4==0 else 'kawara',sector(x-w,x,z,.19,a,b,(y-z)/w)
                if i%4==0:
                    yield 'rafter',rod(polar(x,y-.15,a),polar(x-w,z-.15,a),.15)
        if i%4==0:
            yield 'bridge',rod(polar(19,5.4,a),polar(20,5.4,a),.2)
    yield 'spire',rod((0,12,0),(0,h+12,0),.33)
    for j in range(7):
        yield 'obi',rod((0,h+7.3+j*.57,0),(0,h+7.52+j*.57,0),1.35-j*.15)


def members():
    for i in (-1,0,1):
        yield from place(theatre(2 if i else 3),i*48,abs(i)*12)
