"""Thimphu Cham: speculative five-court tshechu galleries. Metres, Y up."""
from math import pi
import numpy as np
from .akita import rod
from .chichibu import roundwood, spin
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def outrigger():
    """Drop from above before decking. Deep heel behind a shallow throat."""
    xs = [-1,-.39,-.19,.19,.39,1]
    ys = [-.9,-.65,-.38,0]
    zs = [0,.42,.96,1.2]
    def tail(i,j,k):
        return i==2 and ((k==0 and j==2) or (k==1 and j>=1))
    header = cut_stock(xs,ys,zs,lambda i,j,k: not tail(i,j,k))
    arm = cut_stock(xs,ys,[-3,*zs],lambda i,j,k: (1<=i<=3 and j>=1)
                    if not k else tail(i,j,k-1))
    for role,m in [('header',header),('arm',arm)]:
        v = m.vertices
        neck = np.isclose(abs(v[:,0]),.19)&(v[:,2]>0)
        v[neck,0] += np.sign(v[neck,0])*.15*np.minimum(.96,v[neck,2])
        yield role,m


def strip(a,b,h,rise,t,i=0,n=1):
    """Miter both ends of a ring course, split on radial seams."""
    m = block(i/n,(i+1)/n,h,h+t,a,b)
    x,y,z = m.vertices.T
    x[:] = (2*x-1)*z
    y[:] += rise*(z-a)/(b-a)
    return m


def gallery(levels):
    for k in range(levels):
        h = k*5
        for i in range(-6,7):
            x = i*2
            if k or abs(i)>1:
                yield 'plaster',block(x-1,x+1,h,h+4,19,20)
                if k:
                    yield 'sill',block(x-.74,x+.74,h+.94,h+3,20,20.16)
                    for j in (-1,0,1):
                        yield 'ochre',block(x+j*.44-.055,x+j*.44+.055,h+1,h+3,20.16,20.25)
                    yield 'gold',block(x-.91,x+.91,h+3,h+3.21,20,20.42)
            yield 'red',block(x-1,x+1,h+4,h+5,19,20)
            for j in (-1,0,1):
                yield 'ivory',block(x+j*.48-.1,x+j*.48+.1,h+4.31,h+4.69,20,20.18)
            if k or i:
                yield 'post',block(x-.26,x+.26,h+(.18 if k else 0),h+3.5,14.34,14.86)
                for j,r in enumerate(('jade','gold','red')):
                    w = .36+j*.25
                    yield r,block(x-w,x+w,h+3.5+j*.2,h+3.7+j*.2,14.25,14.95)
            for r,m in outrigger():
                if abs(i)==6 and r=='arm':  # stop short of perpendicular return
                    m.vertices[m.vertices[:,2]<0,2] = -1
                yield r,m.apply_translation([x,h+5,14])
            yield 'joist',block(x-.17,x+.17,h+4.38,h+5,15.2,19)
        for s in (-1,1):
            corner = block(13,19,h,h+5,19,20)
            v = corner.vertices
            v[v[:,0]==19,0] = v[v[:,0]==19,2]
            yield 'plaster',corner.apply_scale([s,1,1])
        if not k:
            yield 'lintel',block(-1.14,1.14,3.56,4.1,14.3,14.9)
        for j in range(24):
            yield 'board',strip(11+j/3,11+(j+1)/3,h+5,0,.18)
        for j in range(66):
            x = (j-32.5)/3
            yield 'red',block(x-.056,x+.056,h+5.18,h+6.24,11.1,11.24)
        yield 'gold',strip(11,11.32,h+6.24,0,.17)
    top = levels*5
    for j in range(-5,6):
        x = j*2.5
        yield 'post',block(x-.21,x+.21,top+.18,top+4,15.29,15.71)
        yield 'king',block(x-.15,x+.15,top+4.32,top+7.02,15.35,15.65)
        for z in (9,22):
            yield 'brace',rod((x,top+2,15.5),(x*z/15.5,top+4,z),.18)
    yield 'red',strip(9,22,top+4,0,.32)
    for a,b,y,rise in [(9,15.5,top+4.32,3),(15.5,22,top+7.32,-3)]:
        for i in range(1,44):
            yield 'rafter',strip(a,b,y-.3,rise,.3,4*i-1,176)
        for i in range(88):
            for j in range(6):
                yield 'kawara',strip(a+(b-a)*j/6,a+(b-a)*(j+1)/6,y+rise*j/6,rise/6,.19,i,88)
    yield 'ridge',strip(15.34,15.66,top+7.02,0,.3)
    yield 'gold',strip(15,16,top+7.51,0,.36)
    for i in range(-3,4):
        for r,y,t in [(.44,0,.38),(.28,.38,.54),(.12,.92,.63)]:
            yield 'gold',roundwood(r,t,i*4,top+7.87,15.5)


def dancer(color):
    for j in range(4):
        skirt = roundwood(.86-.13*j,.42,0,.42*j,0)
        v = skirt.vertices
        v[v[:,1]>.42*j+.2,::2] *= 1-.13/(.86-.13*j)
        yield (color if j else 'gold'),skirt
    yield 'mask',roundwood(.39,.65,0,1.68,0)
    for s in (-1,1):
        yield color,rod((0,1.45,0),(s*1.04,1.45+s*.43,0),.28)
        yield 'ivory',roundwood(.095,.13,s*.18,2,.34)
        yield 'gold',rod((s*.18,2.3,0),(s*.47,2.71,0),.13)


def court(levels):
    yield 'apron',block(-22,22,-.45,0,-22,22)
    for side in range(4):
        yield from place(gallery(levels),0,0,side)
    for i in range(16):
        for r,m in dancer(('red','jade','ochre','blue')[i%4]):
            yield r,m.apply_translation([0,0,-6.4]).apply_transform(spin(i*pi/8))


def members():
    yield 'ground',block(-76,76,-1,-.45,-76,76)
    for x,z,n in [(0,0,6),(-49,-49,2),(49,-49,3),(-49,49,3),(49,49,4)]:
        yield from place(court(n),x,z)
