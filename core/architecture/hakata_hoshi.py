"""Hakata Hoshi — imagined star festival around a five-deck sea beacon. Y up, m."""
from math import pi, sin, cos
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .woolhall import block, cut_stock

RADIUS = 39
FLEET = 12


def _stock():
    """Two half bearings close around a turned neck. Drive tapered pins from +Z."""
    xs = [-2,-.99,-.81,-.34,.34,.81,.99,2]
    for lo,hi in [(-.65,0),(0,.65)]:
        zs = [lo,(lo+hi)*.34/.65,hi]
        yield 'jaw',cut_stock(xs,[4,4.31,4.49,4.8],zs,lambda i,j,k:
                              not (i==3 and abs(zs[k]+zs[k+1])<.5 or i in (1,5) and j==1))
    for x in (-.9,.9):
        yield 'pin',block(x-.09,x+.09,4.31,4.49,-.86,.86)


def journal():
    for role,m in _stock():
        m.vertices[:,1] += (m.vertices[:,1]-4.4)*m.vertices[:,2]*.22*(abs(m.vertices[:,1]-4.4)<.1)
        yield role,m


def fixed():
    yield 'keel',block(-2.4,2.4,-.65,1,-7,7)
    yield from journal()
    for s in (-1,1):
        x = 1.6*s
        yield 'post',block(x-.4,x+.4,1,4,-.62,.62)
        for j in range(28):
            z = j*.5-7
            rail = block(2.53*s-.13,2.53*s+.13,.3,1.55,z,z+.5)
            rail.vertices[:,1] += .018*rail.vertices[:,2]**2
            yield 'red',rail
        for z in (-6,-5,5,6):
            yield 'gold',rod((x,1,z),(x,2.6,z),.08)
            yield 'paper',rod((x,2.6,z),(x,3.5,z),.35)


def drum():
    yield 'shaft',rod((0,3.1,0),(0,5.7,0),.32)
    yield 'mast',rod((0,5.7,0),(0,15,0),.32)
    for a,b in [(3.7,3.98),(4.8,5.08)]:
        from trimesh.creation import annulus
        m = annulus(.32,.56,b-a,sections=32)
        m.vertices[:] = m.vertices[:,[1,2,0]]+[0,(a+b)/2,0]
        yield 'collar',m
    for i in range(24):
        def point(j,h,r=3.55):
            return r*cos(j*pi/12),h,r*sin(j*pi/12)
        yield 'rib',rod(point(i,6),point(i,13),.063)
        for h in (6,13):
            yield 'rim',rod(point(i,h),point(i+1,h),.11)
            if not i%3:
                yield 'gold',rod(point(i,h,.3),point(i,h),.105)
        if not i%3:
            yield 'red',rod(point(i,13),point(i,14.9,.29),.09)
        for j in range(8):
            h = 6.24+.84*j
            star = j==round(3.5+3*sin(i*pi/6))
            yield ('star' if star else 'paper' if (i+j)%4 else 'red'),rod(point(i,h),point(i,h+.62),.36 if star else .26)
    yield 'star',rod((0,15,0),(0,16,0),.48)


def flotilla():
    for i in range(FLEET):
        turn = rotation_matrix(2*pi*i/FLEET,[0,1,0])
        for parts in (fixed(),drum()):
            for r,m in parts:
                yield r,m.apply_translation([RADIUS,0,0]).apply_transform(turn)


def beacon():
    yield 'isle',block(-17,17,-1,1,-17,17)
    for level in range(5):
        y,w = 1+8*level,14-2*level
        for j in range(4*w):
            a = .5*j-w
            yield 'board',block(a,a+.5,y,y+.3,-w,w)
        for side in range(4):
            rot = rotation_matrix(side*pi/2,[0,1,0])
            def emit(role,m):
                return role,m.apply_transform(rot)
            for x in range(1-w,w,2):
                yield emit('red',block(x-.26,x+.26,y+.3,y+6, w-1.26,w-.74))
                for k in range(4):
                    a,b = (.4+k*.24,.22) if k%2 else (.23,.55+k*.39)
                    yield emit('gold' if k%2 else 'nuki',block(x-a,x+a,y+6+k*.4,y+6.4+k*.4,w-1-b,w-1+b))
                if x==w-1:
                    continue
                yield emit('sill',block(x+.26,x+1.74,y+.8,y+1,w-1.18,w-.82))
                for k in range(6):
                    h = y+1+.76*k
                    yield emit('paper' if (x+k+level)%5 else 'star',block(x+.27,x+1.73,h,h+.71,w-1.1,w-.9))
            yield emit('beam',block(-w,w,y+7.6,y+8,w-1.3,w-.7))
            # Mitred hip courses leave a clear well for the next storey.
            for k in range(14):
                n = 4*w+12
                for j in range(n):
                    tile = block(2*j/n-1,2*(j+1)/n-1,0,.14,k/14,(k+1)/14)
                    u,v,t = tile.vertices.T
                    v += y+7.85+(5 if level==4 else 0)-(7 if level==4 else 2)*t**.68+.74*u**8*t
                    t[:] = (.24 if level==4 else w-2)*(1-t)+(w+3)*t
                    u *= t
                    yield emit('kawara',tile)
        if level<4:
            for x in range(4-w,w-3,4):
                yield 'beam',block(x-.42,x+.42,y+7.5,y+8,2-w,w-2)
                for z in range(4-w,w-3,4):
                    yield 'post',block(x-.34,x+.34,y+.3,y+7,z-.34,z+.34)
                    yield 'gold',block(x-.7,x+.7,y+7,y+7.5,z-.7,z+.7)
    yield 'gold',rod((0,33.3,0),(0,51,0),.36)
    for j in range(9):
        yield 'red',rod((0,46+j*.5,0),(0,46.2+j*.5,0),1.5-j*.13)


def members():
    yield 'water',block(-50,50,-2,0,-50,50)
    yield from beacon()
    yield from flotilla()
