"""Great tidal gateway and lantern road. Metres; Y up, sea bed at -4."""
from math import pi
import numpy as np
from .garan import place
from .itsukushima import platform, sanctuary, fence
from .kasuga import lantern
from .kigumi import block


def drum(low, high):
    """Sixteen bevelled staves enclose dry-stacked polygonal ballast courses."""
    for i in range(16):
        a = (2*i+1)*pi/16
        for role,r,R,y,h in [('stave',1,1.44,low,high),
                             ('hoop',1.44,1.49,low+.2,low+.45),
                             ('hoop',1.44,1.49,high-.45,high-.2)]:
            m = block(r,R,y,h,-1,1)
            v = m.vertices
            theta = a+v[:,2]*pi/16
            v[:,2] = v[:,0]*np.sin(theta)
            v[:,0] *= np.cos(theta)
            yield role,m
    for j in range(int((high-low)*2)):
        y = low+j*.5
        for i in range(4):
            for k in range(4):
                x,z = (i-2)*.4,(k-2)*.4
                if abs(i-1.5)+abs(k-1.5)<3:
                    yield 'ballast',block(x,x+.4,y,y+.5,z,z+.4)


def trunk():
    yield 'pad',block(-2,2,-4,-3,-2,2)
    yield from drum(-3,7)
    # Solid collars sandwich a transverse tie between cheeks.
    for y in (7,8.5,14,16):
        yield 'collar',block(-1.5,1.5,y,y+.5,-1.5,1.5)
    for s in (-1,1):
        yield 'cheek',block(*sorted((s*.45,s*1.5)),7.5,8.5,-1.5,1.5)
        yield 'head',block(-1.5,1.5,14.5,16,*sorted((s*.5,s*1.5)))
        z = s*6
        yield 'pad',block(-1,1,-4,-3,z-1,z+1)
        yield 'outrigger',block(-.62,.62,-3,7.5,z-.62,z+.62)
        yield 'shoe',block(-.8,.8,8.5,8.78,z-.78,z+.78)
    yield 'yoke',block(-.45,.45,7.5,8.5,-7.4,7.4)
    yield from drum(9,14)
    yield from drum(16.5,19)
    yield 'table',block(-1.65,1.65,19,19.5,-1.65,1.65)


def crossbar():
    # Two vertical keyways immediately outside the heads, batter 1:10.
    yield 'tie',block(-11.5,11.5,14.5,16,-.5,.5)
    for s in (-1,1):
        def piece(role,a,b,y,h,c,d):
            m = block(a,b,y,h,c,d)
            v = m.vertices
            v[v[:,0]==12,0] += (v[v[:,0]==12,1]-14.5)*.1
            if s<0:
                m.apply_scale([-1,1,-1])
            return role,m
        for z in (-.5,.2):
            yield piece('jaw',11.5,12,14.5,16,z,z+.3)
        yield piece('tip',12,14,14.5,16,-.5,.5)
        yield piece('key',11.5,12,14.1,16.55,-.2,.2)


def members():
    yield 'water',block(-40,40,-2.1,-2,-68,66)
    for x in (-10,10):
        yield from place(trunk(),x,0)
    yield from crossbar()
    yield 'tablet',block(-1,1,16,19.5,-.24,.24)
    for s in (-1,1):
        for x in (-.9,.9):
            yield 'gold',block(x-.1,x+.1,16,19.5,*sorted((s*.24,s*.32)))
    for x in range(-18,18):
        for role,y,h,w in [('lintel',19.5,20.6,1.25),('gold',20.6,20.75,1.4),('cap',20.75,21.45,1.55)]:
            m = block(x,x+1,y,h,-w,w)
            m.vertices[:,1] += .055*(abs(m.vertices[:,0])-12).clip(0)**2
            yield role,m
    for x in (-2,2):
        yield from place(platform(-62,42,0),x,0,1)
        yield from place(fence(104),1.9*x,-62,1)
        for z in range(-61,42,2):
            u = 1.5*x
            yield 'standard',block(u-.12,u+.12,0,3.5,z-.12,z+.12)
            if z<41:
                yield 'rack',block(u-.18,u+.18,3.5,3.74,z,z+2)
                for role,m in place(lantern(),u,z+1):
                    yield role,m.apply_translation([0,.53,0])
    for z in range(44,64,4):
        yield from platform(-16,16,z)
    yield from place(sanctuary(),0,52)
