"""Norberg-inspired stepped stamp works. Conjectural replaceable oak cams, Y up."""
from math import cos, sin, pi
import trimesh
from .kigumi import block
from .woolhall import cut_stock


def cam():
    """Square shaft, shouldered lifter, two opposing drifts through its tail."""
    yield 'arbor', cut_stock([-.8,-.2,.2,.8],[-.5,.5],[-.5,-.14,.14,.5],
                             lambda i,j,k: i!=1 or k!=1)
    yield 'lifter', cut_stock([-.32,-.2,-.1,.1,.2,.32],[-.91,-.72,-.5,.5,1.65],
                              [-.2,-.14,.14,.2],lambda i,j,k: j==3 or
                              (0<i<4 and k==1 and not(i==2 and j==1)))
    for upper in (False,True):
        m = block(-.1,.1,*((-.61,-.5) if upper else (-.72,-.61)),-.44,.44)
        x,y,z = m.vertices.T
        seam = y==-.61
        y[seam] += .15*z[seam]
        yield ('drive' if upper else 'backer'),m


def lift(angle):
    """Highest lobe point under the tappet (z >= .76); gravity return envelope."""
    c,s = cos(angle),sin(angle)
    corners = [(y*c-z*s,y*s+z*c) for y,z in ((.5,-.2),(1.65,-.2),(1.65,.2),(.5,.2))]
    height = 1.
    for (y,z),(v,w) in zip(corners,corners[1:]+corners[:1]):
        if z>=.76:
            height = max(height,y)
        if min(z,w)<.76<max(z,w):
            height = max(height,y+(v-y)*(.76-z)/(w-z))
    return height-1


def stamp(angle):
    turn = trimesh.transformations.rotation_matrix(angle,[1,0,0])
    for role,m in cam():
        yield role,m.apply_transform(turn)
    h = lift(angle)
    yield 'tappet',block(-.28,.28,1+h,1.36+h,.76,1.9)
    yield 'ram',block(-.25,.25,-3+h,6+h,1.9,2.4)
    yield 'shoe',block(-.45,.45,-3.6+h,-3+h,1.7,2.6)
    yield 'die',block(-.6,.6,-4,-3.6,1.55,2.75)


def battery(angle):
    for i in range(36):
        x = 2*i-35
        for role,m in stamp(angle+i*pi/2):
            yield role,m.apply_translation([x,4,0])
    for x in range(-36,37,2):
        journal = trimesh.creation.cylinder(.32,.4,sections=32)
        journal.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
        yield 'journal',journal.apply_translation([x,4,0])
        if x%6==0:
            yield 'bearing',block(x-.18,x+.18,0,3.68,-.48,.48)
            yield 'upright',block(x-.28,x+.28,0,9.5,1.45,2.85)
    for y in (2,8):
        for z in (1.6,2.42):
            for x in range(-36,36,6):
                yield 'guide',block(x+.28,x+5.72,y,y+.36,z,z+.28)


def slope(x,w,a,b,t):
    y,z = a
    v,u = b
    m = block(x-w,x+w,0,t,min(z,u),max(z,u))
    m.vertices[:,1] += y+(v-y)*(m.vertices[:,2]-z)/(u-z)
    return m


def shed(angle):
    yield from battery(angle)
    for x in range(-36,37,6):
        yield 'tie',block(x-.27,x+.27,10,10.55,-9,9)
        yield 'collar',block(x-.23,x+.23,16,16.45,-4,4)
        for s in (-1,1):
            for z,h in ((8,10),(3.5,16)):
                yield 'mast',block(x-.29,x+.29,0,10,s*z-.29,s*z+.29)
                if h==16:
                    yield 'queen',block(x-.25,x+.25,10.55,16,s*z-.25,s*z+.25)
            yield 'brace',slope(x,.2,(5,s*7.71),(9.5,s*3.79),.5)
    for s in (-1,1):
        for z,h in ((8,10.55),(3.5,16.45)):
            yield 'plate',block(-37,37,h,h+.45,s*z-.2,s*z+.2)
        for i in range(288):
            x = i*.25-35.875
            for a,b,z in [(0,3,8.38),(8,10,8.38),(14.5,16,3.84)]:
                yield 'red',block(x-.12,x+.12,a,b,s*z-.07,s*z+.07)
            if i%3==0:
                yield 'screen',block(x-.06,x+.06,3,8,s*8.38-.06,s*8.38+.06)
        for a,b,n in [((13.55,3.75),(9.95,9.75),12),((21.2,0),(15.8,4.5),9)]:
            def point(f):
                return a[0]+(b[0]-a[0])*f,s*(a[1]+(b[1]-a[1])*f)
            for i in range(93):
                x = -36.8+i*.8
                yield 'spar',slope(x,.11,point(0),point(1),.46)
                for j in range(n):
                    m = slope(x,.4,point(j/n),point((j+1)/n),.13)
                    yield 'kawara',m.apply_translation([0,.46,0])
    yield 'ridge',block(-37.4,37.4,21.79,22,-.23,.23)


def members(angle=.58):
    for level in range(3):
        z,h = 24*(level-1),5*level
        yield 'ishi',block(-39,39,-1,h,z-12,z+12)
        for role,m in shed(angle):
            yield role,m.apply_translation([0,h,z])
        if level==0:
            yield "ishi",block(39,43,-1,0,z,z+12)
        if level:
            yield "ishi",block(39,43,-1,h-5,z-12,z)
            for i in range(30):
                yield 'tread',block(39,43,h-5,h-5+(i+1)/6,z-12+i*.4,z-12+(i+1)*.4)
            yield 'ishi',block(39,43,-1,h,z,z+12)
