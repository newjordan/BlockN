"""Hakata race court. Imaginary overscale kazari mountains, metres Y up."""
from math import pi, sin, cos
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock
from .garan import slope


BARS = (-4,-2,0,2,4)
EDGES = [p+d for p in BARS for d in (-.3,.3)]


def runner(travel=.55, wing=.2):
    """Blind T track each end; fit shoe from end, then drive transverse stop."""
    if not 0 <= travel <= 2:
        raise ValueError('shoulder past stop')
    ends = [5,8,8.16,9]
    zs = [-z for z in ends[::-1]]+EDGES+ends
    xs = [-.3,-.2,-.1,.1,.2,.3]
    def keep(i,j,k):
        z = abs((zs[k]+zs[k+1])/2)
        if z>5:
            return not (j==1 and (1<=i<=3 or k in (1,15)) or j==0 and i==2)
        return not (j==3 and k%2==0)
    yield 'pole',cut_stock(xs,[1,1.14,1.26,1.4,1.6],zs,keep)
    for s in (-1,1):
        z = 5+travel
        shoe = cut_stock([-.44,-wing,-.1,.1,wing,.44],[.68,1,1.14,1.26],[z,z+1],
                         lambda i,j,k:j==0 or i==2 or j==2 and 1<=i<=3)
        yield 'shoe',shoe.apply_scale((1,1,s))
        yield 'stop',block(-.45,.45,1.14,1.26,8,8.16).apply_scale((1,1,s))


def grid():
    for p in BARS:
        for role,m in runner():
            yield role,m.apply_translation((p,0,0))
        yield 'cross',cut_stock([-5,*EDGES,5],[1.2,1.4,1.8],[p-.3,p+.3],
                                lambda i,j,k:j or i%2==0)
        for z in (-3,3):
            yield 'stand',block(p-.42,p+.42,0,1,z-.46,z+.46)
    for i in range(40):
        yield 'board',block(i/4-5,(i+1)/4-5,1.8,2.1,-5,5)


def fan(y,z,r,silk):
    """Pleated sunburst with contrasting paper tips; common radial seams."""
    for i in range(-16,16):
        a = i*pi/19
        for lo,hi,color in ((.16,.68,silk),(.68,.83,'gold'),(.83,1,'ivory')):
            m = block(0,1,lo,hi,0,.07)
            x,h,d = m.vertices.T.copy()
            m.vertices[:,0] = r*h*(sin(a)*(1-x)+sin(a+pi/19)*x)
            m.vertices[:,1] = y+r*h*(cos(a)*(1-x)+cos(a+pi/19)*x)
            m.vertices[:,2] = z+d+.23*(x if i%2 else 1-x)
            yield color,m
        yield 'rib',rod((0,y,z-.06),(r*sin(a),y+r*cos(a),z+.23*(i%2)-.06),.06)
    yield 'gold',rod((0,y,z-.23),(0,y,z+.32),.18*r)


def mountain(n,silk):
    yield from grid()
    top = 2.1+5*n
    yield 'mast',block(-.39,.39,2.1,top+11,-.39,.39)
    for j in range(n):
        y,r = 2.1+5*j,4-.42*j
        for side in range(4):
            turn = rotation_matrix(side*pi/2,[0,1,0])
            def put(role,m):
                return role,m.apply_transform(turn)
            yield put('red',block(-r-.22,-r+.22,y+(.16 if j else 0),y+4.5,r-.22,r+.22))
            yield put('gold',block(-r-.22,r-.22,y+4.5,y+5,r-.25,r+.25))
            for s in (-1,1):
                yield put('brace',rod((s*r,y,r),(0,y+4.5,r),.125))
                yield put('rib',rod((s*r,y+3.3,r),(s*(r+1),y+4.5,r+1),.12))
            # Flared skirt and pendant lantern festoons
            for k in range(-12,12):
                for l in range(4):
                    a = r+.5*l
                    m = block(k/12,(k+1)/12,0,.13,a,a+.5)
                    x,h,z = m.vertices.T
                    h += y+4.5-.64*(z-r)+.46*x**4
                    x *= z
                    yield put('kawara' if l<3 else 'vermilion',m)
            for k in range(-5,6):
                x = k*(r+1.75)/5
                b = y+1.2+.65*(k/5)**2
                yield put('cord',rod((x,b+.8,r+1.75),(x,y+3.42+.46*(k/5)**4,r+1.75),.032))
                for lo,hi,w,c in ((0,.12,.18,'ridge'),(.12,.8,.285,silk if k%2 else 'ivory'),(.8,.92,.18,'ridge')):
                    yield put(c,rod((x,b+lo,r+1.75),(x,b+hi,r+1.75),w))
        for k in range(-10,10):
            a,b = k*r/10,(k+1)*r/10
            for lo,hi in ((-r,-.39),(.39,r)):
                yield 'deck',block(a,b,y+5,y+5.16,lo,hi)
            if a<-.39:
                yield 'deck',block(a,min(-.39,b),y+5,y+5.16,-.39,.39)
            if b>.39:
                yield 'deck',block(max(.39,a),b,y+5,y+5.16,-.39,.39)
    for s in (-1,1):
        for role,m in fan(top+6,-.75,6,silk):
            yield role,m.apply_scale((1,1,s))
    yield 'gold',rod((0,top+11,0),(0,top+14,0),.19)


def tribune():
    for i in range(-28,28):
        x = i*2
        for z,h in ((12,10),(24,16)):
            yield 'post',block(x-.2,x+.2,0,h,z-.2,z+.2)
        yield slope('rafter',x-.2,x+.2,10,26,lambda x,z:4+.5*z,.35)
        for j in range(32):
            z = 10+j*.5
            yield slope('kawara',x,x+2,z,z+.5,lambda x,z:4.35+.5*z,.14)
        for j in range(12):
            y,z = .5+.48*j,12+j
            yield 'tread',block(x,x+2,y-.2,y,z,z+1)
            yield 'leg',block(x+.75,x+1.25,0,y-.2,z+.38,z+.62)
            for k in range(3):
                a = x+.12+.61*k
                yield 'seat',block(a,a+.54,y,y+.34,z+.31,z+.88)


def members():
    yield from tribune()
    for i,silk in enumerate(('blue','red','jade','purple','red','jade','blue')):
        for role,m in mountain(6-abs(i-3),silk):
            yield role,m.apply_translation(((i-3)*16,0,0))
