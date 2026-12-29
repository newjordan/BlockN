"""Stern — imagined Swiss three-way larch crossing and island chapel. Metres, Y up."""
from math import pi, sqrt
from itertools import product
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock, brace


SIDES = (-1,1)


def bent(foot, slope=.12):
    """Two spandrel posts locked over a common floor beam by sloping forelocks."""
    if not .05 <= slope <= .2 or foot >= 21:
        raise ValueError('invalid forelock or spandrel')
    xs = [-.4,-.24,.24,.4]
    yield 'summer',cut_stock(xs,[21,22],[-4.6,-3.94,-3.46,3.46,3.94,4.6],
                             lambda i,j,k: i!=1 or k not in (1,3))
    for s in SIDES:
        z = 3.7*s
        post = cut_stock(xs,[foot,21,22,22.25,22.55],[-.4,-.24,-.11,.11,.24,.4],
                         lambda i,j,k: not j or i==1 and 1<=k<=3 and (j,k)!=(2,2))
        key = block(-.76,.76,22,22.25,-.11,.11)
        for role,m in [('spandrel',post),('forelock',key)]:
            p = m.vertices
            top = p[:,1]==22.25
            p[top,1] += s*slope*p[top,0]
            yield role,m.apply_translation([0,0,z])


def arch(i):
    return 4+12*(1-((i-6)/6)**2)


def panel(a,b,y,h,t,z,w):
    m = block(a,b,y,y+t,z-w/2,z+w/2)
    m.vertices[:,1] += h*(m.vertices[:,0]-a)/(b-a)
    return m


def crossing():
    for i in range(13):
        x,y = 9+4*i,arch(i)
        for role,m in bent(y+3):
            yield role,m.apply_translation([x,0,0])
        for s in SIDES:
            z = s*3.7
            yield 'node',block(x-.4,x+.4,y,y+3,z-.45,z+.45)
            if i<12:
                rise = arch(i+1)-y
                for j in (0,2.4):
                    yield 'chord',panel(x+.4,x+3.6,y+j,rise,.6,z,.9)
                for d in SIDES:
                    yield 'web',panel(x+.4,x+3.6,y+(2.04 if d<0 else .6),rise+d*1.44,.36,z+d*.22,.44)
            yield 'pillar',block(x-.19,x+.19,22.25,26.6,s*3.03-.19,s*3.03+.19)
            for d in SIDES:
                if 0<=i+d<=12:
                    yield 'knee',brace(x,24.6,s*3.03,d*1.55,2)
            roof = block(x-.15,x+.15,30.6,30.9,*sorted((0,s*4.5)))
            roof.vertices[:,1] -= .71*abs(roof.vertices[:,2])
            yield 'rafter',roof
        yield 'tie',block(x-.22,x+.22,27,27.4,-4.5,4.5)
        yield 'king',block(x-.18,x+.18,27.4,30.6,-.18,.18)
    for s in SIDES:
        yield "plate",block(8.81,57.19,26.6,27,3.03*s-.2,3.03*s+.2)
        for y,i in product((22.25,23.55),range(12)):
            yield 'rail',block(9.19+4*i,12.81+4*i,y,y+.18,3.03*s-.1,3.03*s+.1)
        for i in range(192):
            x = 9+.25*i
            if i%16 not in (0,15):
                yield 'spindle',block(x+.06,x+.19,22.43,23.55,3.03*s-.07,3.03*s+.07)
        for i,j in product(range(144),range(18)):
            x = 9+i/3
            m = block(x,x+1/3,30.9,31.05,*sorted([s*j/4,s*(j+1)/4]))
            m.vertices[:,1] -= .71*abs(m.vertices[:,2])
            yield ('copper' if j in (0,16) or (i+j)%24==0 else 'kawara'),m
    for z in range(-3,4):
        yield 'runner',block(9,57,22,22.15,z-.1,z+.1)
    for i in range(240):
        x = 9+i/5
        yield 'board',block(x,x+.2,22.15,22.25,-3.25,3.25)
    yield 'ishi',block(56.6,62,0,4,-5,5)
    yield 'sangi',block(57.4,62,4,21,-5,5)
    yield 'approach',block(57.4,62,21,22.25,-5,5)


def sector(a,b,y,h,t):
    m = panel(a,b,y,h,t,0,2)
    m.vertices[:,2] *= m.vertices[:,0]/sqrt(3)
    return m


def chapel(door):
    yield 'ishi',sector(.01,9,0,0,4)
    yield 'sangi',sector(.01,8.6,4,0,17)
    yield 'board',sector(.01,8.6,21,0,1.25)
    if door:
        yield 'board',sector(8.6,9,22,0,.25)
    for j in range(-4,5):
        z = j*1.1
        if not door or abs(j)>=2:
            yield 'stave',block(8,8.5,22.25,33,z-.18,z+.18)
        if j<4 and (not door or j not in (-2,-1,0,1)):
            for n in range(20):
                yield ('glass' if 6<=n<16 else 'plaster'),block(8.1,8.35,22.25+n*.5,22.75+n*.5,z+.18,z+.92)
    yield 'nuki',sector(7.9,8.6,33,0,1.4)
    for y in (31.2,32.4):
        yield 'nuki',sector(7.9,8.6,y,0,.6)
    for a,b,y,h in [(5,10.4,37,-4),(2.5,6,43,-3),(.12,3.5,58,-11)]:
        for i in range(24):
            yield ('gold' if i in (0,22) else 'copper'),sector(a+(b-a)*i/24,a+(b-a)*(i+1)/24,y+h*i/24,h/24,.32)
        if a>1:
            for z in (-.46,0,.46):
                yield 'stave',block(a-.5,a,y-3 if a==5 else y-2.8,y+3,z*a-.16,z*a+.16)
            yield 'nuki',sector(a-.6,a+.2,y+2.5,0,.5)
    yield 'stave',sector(1.8,2.5,46,0,1)


def members():
    yield 'river',block(-49,68,-1,0,-62,62)
    for i in range(6):
        turn = rotation_matrix(i*pi/3,[0,1,0])
        for role,m in chapel(i%2==0):
            yield role,m.apply_transform(turn)
        if not i%2:
            for role,m in crossing():
                yield role,m.apply_transform(turn)
    yield 'gold',block(-.16,.16,57,61,-.16,.16)
    yield 'gold',block(-1,1,59.7,60,-.15,.15)
