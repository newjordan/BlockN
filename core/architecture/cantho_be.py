"""Cần Thơ Bè — imagined Vietnamese produce flotilla under three palm vaults. Y up."""
from math import pi, cos
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .hakama_shoro import rod


def rib(p=.06):
    """Split the bilge lap fore/aft; square treenails drive along the keel."""
    if not .04 <= p <= .09:
        raise ValueError('peg half width')
    y = [0,.2-p,.2+p,.4]
    z = [-3,-2.8-p,-2.8+p,-2.6,2.6,2.8-p,2.8+p,3]
    yield 'floor',cut_stock([-.2,0,.2],y,z,lambda i,j,k: k==3 or i==0 and not (j==1 and k in (1,5)))
    for s in (-1,1):
        m = cut_stock([-.2,0,.2],y+[2],z[4:],lambda i,j,k: j==3 or i==1 and not (j==k==1))
        if s<0:
            m.apply_scale([1,1,-1])
        yield 'mangrove',m
        yield 'peg',block(-.26,.26,.2-p,.2+p,s*2.8-p,s*2.8+p)


def barge(n):
    stock = list(rib())
    for x in range(-6,7):
        for role,m in stock:
            yield role,m.copy().apply_translation([x,0,0])
    yield 'keel',block(-6.25,6.25,-.18,0,-3,3)
    for s in (-1,1):
        for j in range(10):
            yield 'lacquer' if j in (1,8) else 'plank',block(-6.25,6.25,j*.2,j*.2+.2,s*3.08-.08,s*3.08+.08)
        for j in range(5):
            # Sheer rises while the half-breadth contracts to a narrow stem.
            for k in range(11):
                m = (block(j,j+1,-.18,0,-3,3) if k==10 else
                     block(j,j+1,k*.2,k*.2+.2,3,3.16))
                for v in m.vertices:
                    u = v[0]/5
                    v[:] = 6.25+3*u,v[1]+1.45*u*u,v[2]*(1-.94*u)
                if s<0:
                    m.apply_scale([-1,1,1])
                if k!=10:
                    yield 'lacquer' if k in (1,8) else 'plank',m.copy().apply_scale([1,1,-1])
                yield 'keel' if k==10 else 'lacquer' if k in (1,8) else 'plank',m
        yield 'stem',block(s*9.34-.09,s*9.34+.09,1.27,3.9,-.19,.19)
    for i in range(40):
        yield 'board',block(i*.31-6.2,i*.31-5.9,2,2.16,-3.18,3.18)
    fruit = ('mango','lime','dragon')[n%3]
    for x in (-4,-2,0,2,4):
        for z in (-1.8,1.8):
            yield 'tray',block(x-.86,x+.86,2.16,2.33,z-.72,z+.72)
            for a in range(-2,3):
                for b in range(4):
                    yield fruit,trimesh.creation.icosphere(subdivisions=0,radius=.185).apply_translation([x+a*.33,2.487,z+b*.33-.495])
    yield 'pole',rod((-5.8,2.16,0),(-5.8,8,0),.08)
    yield 'boom',rod((-5.8,7.8,0),(-4,7.8,0),.07)
    for j in range(3):
        x = -5.36+j*.57
        yield 'string',rod((x,7.8,0),(x,7-j*.55,0),.025)
        yield fruit,trimesh.creation.icosphere(subdivisions=1,radius=.29).apply_translation([x,7-j*.55,0])


def arcade(h):
    def height(x,z):
        return 7+(h-7)*(1-(z/9)**2)+1.7*cos(pi*x/10)

    def bent(a,b,i,d,t):
        m = block(a,b,d,d+t,i,i+1)
        for v in m.vertices:
            v[1] += height(v[0],v[2])
        return m

    for s in (-1,1):
        for x in range(-50,51,5):
            yield 'pile',rod((x,-2,s*8),(x,height(x,8)-.42,s*8),.34)
            yield 'bearer',block(x-.18,x+.18,1.22,1.53,s*6.25-2,s*6.25+2)
            for i in range(8):
                yield 'collar',rod((x,2+i*.14,s*8),(x,2.1+i*.14,s*8),.38)
        for j in range(400):
            yield 'board',block(j*.25-50,j*.25-49.76,1.96,2.16,s*6-1.75,s*6+1.75)
        for z in (5,7):
            yield 'stringer',block(-50,50,1.53,1.96,s*z-.2,s*z+.2)
    for x in range(-50,51,5):
        for i in range(-9,9):
            yield 'arch',bent(x-.21,x+.21,i,-.42,.42)
    for j in range(160):
        a = j*.625-50
        for i in range(-9,9):
            batten = bent(a,a+.625,i,0,.14)
            # Interpolate along the panel chord, not the ideal parabola.
            for v in batten.vertices:
                if v[2] > i:
                    v[1] += .86*(height(v[0],i)-height(v[0],i+1))
                    v[2] = i+.14
            yield 'batten',batten
            color = ('palm','leaf','straw','leaf','rust')[(int(abs(i+.5))+abs(j%16-8)//2)%5]
            yield color,bent(a,a+.625,i,.14,.08+.05*((i+j)%2))


def members():
    yield 'river',block(-58,58,-1,.64,-33,33)
    for lane in (-1,0,1):
        for role,m in arcade(15 if lane else 23):
            yield role,m.apply_translation([0,0,20*lane])
        for j in range(-2,3):
            for role,m in barge(j+lane):
                yield role,m.apply_translation([20*j,0,20*lane])
            for s in (-1,1):
                yield 'gangway',block(20*j-.72,20*j+.72,2,2.16,20*lane+s*3.715-.535,20*lane+s*3.715+.535)
