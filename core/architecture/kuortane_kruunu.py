"""Kruunu. Imagined Finnish double-cross log church, nine faceted vaults. Y up, m."""
from math import pi, sin, cos
from .woolhall import block, cut_stock
from .petajavesi_crib import T, turn, wedge

AXES = (-27,-9,9,27)


def crossing(cog=.22):
    """Full grillage. Twin raised lands across each lap, square locking drift."""
    if not .16 <= cog <= .32:
        raise ValueError('land width')
    local = [-.75,-.15-cog,-.15,.15,.15+cog,.75]
    long = [-28]+[c+d for c in AXES for d in local]+[28]
    levels = [15,15.75,16.12,16.5]
    def keep(i,j,k,lower):
        # Longitudinal station 0 is the run between crossings.
        if i%6==0:
            return True
        a,b = (i%6-1,k) if lower else (k,i%6-1)
        if a==b==2:
            return False
        return lower == (j==0 or j==1 and a in (1,3))
    for c in AXES:
        yield 'summer',cut_stock(long,levels,[c+d for d in local],lambda i,j,k:keep(i,j,k,True))
        yield 'binder',cut_stock([c+d for d in local],levels,long,lambda i,j,k:keep(k,j,i,False))
        for z in AXES:
            yield 'drift',block(c-.15,c+.15,14.75,16.5,z-.15,z+.15)


def facet(height,rise):
    # Splayed apron: ray intersection with square curb at the outer end.
    for i in range(-8,8):
        m = wedge(8.25,9,16.5,.32,i/8,(i+1)/8)
        yield 'apron',m
    for j in range(height):
        yield 'log' if j%2 else 'spruce',wedge(8,8.5,16.82+j*.4,.4)
    h = 16.82+.4*height
    for i in range(-6,6):
        yield 'amber',wedge(8.23,8.28,h,2.4,i/6,(i+1)/6)
        yield 'cream',wedge(8,8.5,h,2.4,i/6,(i+.23)/6)
    yield 'gold',wedge(7.9,8.7,h+2.4,.36)
    # Quarter-ellipse meridian, each course closed against the preceding one.
    def profile(j):
        return .55+8.25*cos(j*pi/32),h+2.76+rise*sin(j*pi/32)
    for j in range(16):
        a,y = profile(j)
        b,v = profile(j+1)
        for i in range(-8,8):
            m = block(0,1,0,.24,i/8,(i+1)/8)
            r,t,z = m.vertices.T
            t[:] += y+(1-r)*(v-y)
            r[:] = a+(1-r)*(b-a)
            z[:] *= T*r
            yield ('tar','slate','tar','ash')[(i+j//2)%4],m
    top = profile(16)[1]+.24
    yield 'gold',wedge(.12,.55,top,.6)


def crown(height,rise):
    for n in range(8):
        for role,m in facet(height,rise):
            if role=='apron' and n%2:
                x,_,z = m.vertices.T
                outer = x==9
                x[outer] = 9*2**.5-abs(z[outer])
            yield from turn([(role,m)],n)
    top = 19.82+.4*height+rise
    yield 'cross',block(-.12,.12,top,top+4,-.12,.12)
    yield 'cross',block(-1.14,1.14,top+2.54,top+2.8,-.12,.12)


def arm():
    # Central opening beneath a steep shingled porch.
    for j in range(50):
        for i in range(-9,9):
            if -2<=i<2 and j<20:
                continue
            glass = i%3==1 and (10<=j<22 or 30<=j<43)
            yield 'amber' if glass else ('red','rust')[j%2],block(27.75,28.24,j*.3,j*.3+.294,3*i,3*i+3)
    yield 'rust',block(27.75,28.24,15,16.82,-27,27)
    for i in range(-9,10):
        yield 'cream',block(28.24,28.53,0,15,3*i-.16,3*i+.16)
    yield 'floor',block(28.24,43,-1,0,-7,7)
    for s in (-1,1):
        def span(a,b):
            return sorted((a*s,b*s))
        for j in range(24):
            yield ('red','rust')[j%2],block(28.53,42,j*.3,j*.3+.296,*span(6,6.6))
            yield 'red',block(42,42.5,j*.3,j*.3+.296,*span(2 if j<16 else 0,6.6))
        for i in range(30):
            for j in range(14):
                m = block(28.5+i*.5,29+i*.5,13.8,14.1,*span(j*.5,j*.5+.5))
                m.vertices[:,1] -= abs(m.vertices[:,2])
                yield ('tar','ash','slate')[i%3],m
        for i in range(20):
            a = i*.33
            m = block(42,42.5,7.2,13.8,*span(a,a+.329))
            x,y,z = m.vertices.T
            y[y>8] -= abs(z[y>8])
            yield 'cream' if i%4==0 else 'red',m
        for row in range(12):
            for i in range(9):
                x,z = 10+row*1.36,s*(2+i*.7)
                yield 'seat',block(x,x+.56,0,.56,z-.34,z+.34)
                yield 'pine',block(x+.46,x+.56,.56,1.22,z-.34,z+.34)
    for j in range(6):
        yield 'step',block(43+j*.42,43.42+j*.42,-1,-j/6,-3,3)


def members():
    yield 'earth',block(-49,49,-2,-1,-49,49)
    yield 'floor',block(-28.24,28.24,-1,0,-28.24,28.24)
    yield from crossing()
    for x in AXES:
        for z in AXES:
            for a,b,w,role in [(0,1,1,'step'),(1,13,.66,'pine'),(13,14,.84,'cream'),(14,14.75,1,'red')]:
                yield role,block(x-w,x+w,a,b,z-w,z+w)
            yield 'cap',cut_stock([x-1,x-.15,x+.15,x+1],[14.75,15],[z-1,z-.15,z+.15,z+1],lambda i,j,k:i!=1 or k!=1)
    for n in range(0,8,2):
        yield from turn(arm(),n)
    for x in (-18,0,18):
        for z in (-18,0,18):
            rank = (x==0)+(z==0)
            for role,m in crown((3,10,28)[rank],(5,8,13)[rank]):
                yield role,m.apply_translation([x,0,z])
