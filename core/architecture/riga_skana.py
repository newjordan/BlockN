"""Skaņa — speculative Baltic pine great guild auditorium, metres Y up."""
from math import cos, pi
from .woolhall import block, cut_stock


def truss(slope=.09):
    """Two through feet in a single tie; counter-driven cotters fill each eye."""
    if not .04 <= slope <= .14:
        raise ValueError('cotter draft')
    levels = [16,16.28,16.72,17]
    xs = [-.6,-.32,.32,.6]
    zs = [-16]+[z+d for z in (-6,6) for d in (-.48,-.2,.2,.48)]+[16]
    yield 'tie',cut_stock(xs,levels,zs,lambda i,j,k: not (
        i==1 and k%4!=0 or j==1 and k in (2,6)))
    for c in (-6,6):
        post = cut_stock([-.56,-.32,.32,.56],[15.64,*levels,27],
            [c+d for d in (-.62,-.48,-.2,.2,.48,.62)],
            lambda i,j,k: j==4 or i==1 and 1<=k<=3 and (j,k)!=(2,2))
        _,y,z = post.vertices.T
        y[y==27] += .4*(6.62-abs(z[y==27]))
        yield 'queen',post
        for s in (-1,1):
            m = block(-1.08+s*.16,1.08+s*.16,*sorted((16.5,16.5+.22*s)),c-.2,c+.2)
            x,y,_ = m.vertices.T
            y[y==16.5] += slope*x[y==16.5]
            yield 'sun' if s==1 else 'sea',m


def soffit(x,z):
    return 12.9+1.45*cos(x*pi/15)-.026*z*z


def strip(x,a,b,z,lo,hi):
    m = block(a,b,lo,hi,z,z+1)
    for v in m.vertices:
        v[1] += soffit(x,v[2])
    return m


def bay(x):
    yield from truss()
    yield 'strainer',block(-.51,.51,25.9,27,-5.38,5.38)
    for s in (-1,1):
        def span(a,b):
            return sorted((s*a,s*b))
        yield 'pier',block(-.87,.87,0,.8,*span(14.13,15.87))
        yield 'pine',block(-.59,.59,.8,16,*span(14.4,15.6))
        for a,b,h,p in [(0,6.62,29.648,.4),(6.62,16.62,27,1.1)]:
            m = block(-.56,.56,h,h+.84,*span(a,b))
            m.vertices[:,1] -= p*(abs(m.vertices[:,2])-a)
            yield 'blade',m
        for k in (0,1):
            m = block(-.39,.39,0,1,*span(7.5+k*4,8.25+k*4))
            _,y,z = m.vertices.T
            y[:] = 17+y*(10-1.1*(abs(z)-6.62))
            yield 'pine',m
        for d in (3,9):
            m = block(-.14,.14,0,16,*span(d-.14,d+.14))
            for v in m.vertices:
                if v[1]==0:
                    v[1] = soffit(x,s*d)+.4-.026*(v[2]-s*d)*(2*s*d+(1 if v[2]>s*d else -1))
            # Include the central arris where the two facets meet.
            for side in (-1,1):
                half = m.copy()
                for v in half.vertices:
                    if side*(v[2]-s*d)<0:
                        v[2] = s*d
                        if v[1]<16:
                            v[1] = soffit(x,s*d)+.4
                yield 'sling',half
    for z in range(-13,13):
        yield 'rib',strip(x,-.21,.21,z,0,.4)
        for i in range(-6,6):
            yield ('birch','honey','maple')[(z+i)%3],strip(x,i*.39,i*.39+.39,z,-.15,0)
        for a in (-2.34,2.24):
            yield 'gold',strip(x,a,a+.1,z,-.23,-.15)


def members():
    yield 'square',block(-64,64,-2,-1,-35,35)
    yield 'floor',block(-53,53,-1,0,-20,20)
    for x in range(-45,46,5):
        for role,m in bay(x):
            yield role,m.apply_translation((x,0,0))
    for s in (-1,1):
        def span(a,b):
            return sorted((s*a,s*b))
        for i in range(-100,100):
            x = i*.5
            for j in range(24):
                a,p,h,d = (0,.4,30.488,6.62/8) if j<8 else (6.62,1.1,27.84,.7)
                z = a+d*(j if j<8 else j-8)
                m = block(x,x+.5,h,h+.24,*span(z,z+d))
                m.vertices[:,1] -= p*(abs(m.vertices[:,2])-a)
                yield ('patina','copper','jade','copper')[(i+j//3)%4],m
            if abs(x+.25)<48:
                for j in range(16):
                    if abs(x+.25)<4 and j<6: continue
                    yield 'amber' if i%10 in (3,4,5,6) and j in (3,4,5,9,10,11,12,13) else 'red',block(x,x+.5,j,j+1,*span(16,16.4))
        for j in (6,14,15):
            yield 'pine',block(-48,48,j,j+.42,*span(16.4,16.9))
            for i in range(-47,48):
                yield 'gold' if i%5==0 else 'honey',block(i-.2,i+.2,j,j+.42,*span(16.9,17.24))
        for i in range(-32,32):
            z = i*.5
            h = min(30.488-.4*abs(z+.25),27.84-1.1*(abs(z+.25)-6.62))
            for j in range(0,int(h),2):
                yield 'amber' if j in (18,20,22) and i%5<3 else 'red',block(*span(48,48.6),j,min(h,j+2),z,z+.5)
            yield 'pine',block(*span(48.6,49),0,h+.6,z,z+.12)
        for n in range(8):
            yield 'pier',block(-5,5,-1,-n/8,*span(20+n*.42,20.42+n*.42))
        for n in range(34):
            x = n*2-27
            for k in range(3):
                for j in range(6):
                    z = s*(1.6+k*4+j*.55)
                    yield 'bench',block(x,x+.62,0,.54,z-.26,z+.26)
                    yield 'velvet',block(x+.52,x+.62,.54,1.24,z-.26,z+.26)
    yield 'stage',block(-47,-30,0,1.4,-13,13)
    for i in range(-40,41):
        z = i*.3
        h = 7+2*cos(i*pi/10)+1.6*cos(i*pi/20)-.024*z*z
        yield 'pipe',block(-44,-43,1.4,h,z-.13,z+.13)
        yield 'gold',block(-44,-42.95,h,h+.25,z-.14,z+.14)
        yield 'sea',block(-43,-42.98,2.1,2.36,z-.11,z+.11)
