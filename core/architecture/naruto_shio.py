"""Naruto Shio — speculative Japanese mawari-butai, spiral fleet. Metres, Y up."""
from math import pi, sin, tan
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock

ARMS = range(6)


def guide():
    return cut_stock([4,30],[0,.2,.6,1],[-.8,-.55,-.25,.25,.55,.8],
                     lambda i,j,k: j==0 or k in (0,4) or (j==2 and k!=2))


def bogie(p=.09):
    """A captive T foot swells at the shoulder, then passes through the keel."""
    x = [-2,-.45,-p,p,.45,2]
    z = [-.55,-.25,.25,.55]
    yield 'shoe',cut_stock(x,[.2,.6,1.2,1.5-p,1.5+p,1.8,2],z,
        lambda i,j,k: j==0 or k==1 and (j==1 or 1<=i<=3 and not (i==2 and j==3)))
    yield 'keel',cut_stock(x,[1.2,1.5-p,1.5+p,1.8],z,
        lambda i,j,k: not (k==1 and 1<=i<=3 or i==2 and j==1))
    yield 'key',block(-p,p,1.5-p,1.5+p,-.84,.84)


def ship(index):
    yield from bogie()
    for i in range(44):
        z = (i-22)*.25
        f = ((z+.125)/5.5)**2
        w = 2.4-2*f
        h = 2.32+1.4*f
        yield 'board',block(-w,w,2.12,h,z,z+.25)
        for s in (-1,1):
            yield 'nuki',block(s*w-.09,s*w+.09,h,h+.62,z,z+.25)
            yield 'gold',block(s*w-.12,s*w+.12,h+.62,h+.72,z,z+.25)
    for x in (-1,1):
        yield 'sill',block(x-.17,x+.17,1.8,2.12,-4.1,4.1)
    yield 'mast',block(-.16,.16,2.32,14,-.16,.16)
    for j in range(36):
        y = 4+j*.25
        x = .25+1.35*sin(pi*j/35)
        yield 'rib',block(.16,x,y,y+.08,-.08,.08)
        yield 'rib',block(x,x+.06,y,y+.08,-3,3)
        for k in range(-12,12):
            sun = (k+.5)**2+(j-17.5)**2<45
            dye = ('red','blue','gold')[index%3] if sun or abs(k+.5)>10 else 'silk'
            m = block(x+.06,x+.1,y,y+.25,k*.25,(k+1)*.25)
            m.vertices[:,0] += (m.vertices[:,1]-y)*5.4*(sin(pi*(j+1)/35)-sin(pi*j/35))
            yield dye,m


def sector(a,b,y,h=0):
    m = block(a,b,y,y+.14,-1,1)
    x = m.vertices[:,0]
    m.vertices[:,2] *= x*tan(pi/144)
    m.vertices[:,1] += h*(x-a)/(b-a)
    return m


def gallery(i):
    for j in range(15):
        a = 32+j
        y = 1+j*.46
        yield 'tread',sector(a,a+1,y)
        for h in (y-.28,y-.14):
            yield 'board',sector(a,a+1,h)
        if i%3==0:
            m = sector(a,a+1,y-.42)
            low = m.vertices[:,1]<y-.35
            m.vertices[low,1] = y-.74+.46*(m.vertices[low,0]-a)
            # Keep a finite land at the high end.
            m.vertices[low,1] -= .04
            yield 'nuki',m
        if i%12:
            yield 'seat',sector(a+.35,a+.85,y+.38)
            for h in (y+.14,y+.26):
                yield 'sill',sector(a+.48,a+.7,h)
    if i%3==0:
        for x in (33,46):
            yield 'ishi',block(x-.61,x+.61,-1,0,-.61,.61)
            yield 'nuki',block(x-.32,x+.32,0,15,-.32,.32)
            for k in range(4):
                w = .55+.42*k
                yield 'gold' if k%2 else 'nuki',block(x-w,x+w,15+.36*k,15.36+.36*k,-.48,.48)
        yield 'board',block(31,48,16.44,17,-.33,.33)
        yield 'sill',sector(32,47,.08,6.9)
    for a in (33,46):
        yield 'nuki',sector(a-.26,a+.26,17)
    for j in range(24):
        a = 28+j*.92
        def roof(r):
            return 23-.54*abs(r-40)+.022*(r-40)**2
        yield 'kawara',sector(a,a+.92,roof(a),roof(a+.92)-roof(a))
        if i%3==0:
            m = block(a,a+.92,17.14,roof(a),-.16,.16)
            m.vertices[:,1] += (m.vertices[:,0]-a)*(roof(a+.92)-roof(a))/.92*(m.vertices[:,1]>18)
            yield 'board',m
    yield 'gold',sector(39.7,40.3,23)


def members():
    for i in range(144):
        turn = rotation_matrix(i*pi/72,[0,1,0])
        for role,m in gallery(i):
            yield role,m.apply_transform(turn)
        for j in range(46):
            a = .2+j*.69
            yield ('foam' if (i+2*j)%24<3 else 'sea'),sector(a,a+.69,-1).apply_transform(turn)
    for i in range(144):
        turn = rotation_matrix(i*pi/72,[0,1,0])
        for j in range(5):
            yield 'ishi',sector(.1,3,-.84+.14*j).apply_transform(turn)
        yield 'rotor',sector(.1,6,-.14).apply_transform(turn)
        yield 'drum',sector(.1,2,0,3).apply_transform(turn)
    for i in ARMS:
        turn = rotation_matrix(i*pi/3,[0,1,0])
        yield 'guide',guide().apply_transform(turn)
        for role,m in ship(i):
            yield role,m.apply_translation([26,0,0]).apply_transform(turn)
