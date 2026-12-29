"""Sora — speculative Gamo highland council house and three satellite lodges.
Y up. Basket shells are open sun screens, not a weatherproof covering.
"""
from math import pi, sin, cos, tan
import trimesh
from .woolhall import block, cut_stock, brace


def head(r,h,p=.075):
    """Mitred eucalyptus curb, shouldered blade and two radial square pins."""
    xs = [-.46,-.32,-.16-p,-.16+p,.16-p,.16+p,.32,.46]
    ys = [h,h+.44-p,h+.44+p,h+.9]
    zs = [-.46,-.2,.2,.46]
    beam = cut_stock([-1,*xs[1:-1],1],ys,zs,
                     lambda i,j,k: not (k==1 and 1<=i<=5 or j==1 and i in (2,4)))
    x,y,z = beam.vertices.T
    ends = abs(x)==1
    x[ends] *= (r+z[ends])*tan(pi/16)
    yield 'curb',beam.apply_translation([0,0,r])
    post = cut_stock(xs,[.4,*ys,h+1.08],zs,
                     lambda i,j,k: j==0 or k==1 and 1<=i<=5 and not (j==2 and i in (2,4)))
    yield 'eucalyptus',post.apply_translation([0,0,r])
    for a in (-.16,.16):
        yield 'pin',block(a-p,a+p,h+.44-p,h+.44+p,r-.65,r+.65)


def turn(i,n):
    return trimesh.transformations.rotation_matrix(2*pi*i/n,[0,1,0])


def node(r,h,j,n):
    t = j/n
    return 1+(r-1)*cos(pi*t/2),h+.9+r*(1.6*t+.34*sin(pi*t))


def basket(r,h,n):
    # A pick bends from outside one upright to inside the next. Keep a
    # flat seat across each rib before reversing in the open bay.
    a = 2*pi/n
    for j in range(n):
        w,y = node(r,h,j,n)
        v,b = node(r,h,j+1,n)
        rib = block(-.038,.038,y,b,-.08,.08)
        rib.vertices[:,2] += w+(v-w)*(rib.vertices[:,1]-y)/(b-y)
        picks = []
        for sign in (-1,1):
            m = cut_stock([0,1,2,3],[.12,.88],[-.032,.032],lambda *_: True)
            for pt in m.vertices:
                k,t,d = pt
                radius = w+(v-w)*t
                angle = (0,.044/radius,a-.044/radius,a)[int(k)]
                rho = radius+d+sign*(.112 if k<2 else -.112)
                pt[:] = rho*sin(angle),y+t*(b-y),rho*cos(angle)
            picks.append(m)
        for i in range(n):
            mat = turn(i,n)
            yield 'rib',rib.copy().apply_transform(mat)
            band = (j+min(i%8,8-i%8))%16
            role = 'red' if band<3 else 'black' if band==3 else 'cream' if band<6 else 'straw'
            yield role,picks[(i+j)%2].copy().apply_transform(mat)
    top = node(r,h,n,n)[1]
    crown = trimesh.creation.revolve([[0,0],[1.38,0],[.32,1.6],[.18,2.7],[0,2.7]],sections=n)
    crown.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    yield 'capwood',crown.apply_translation([0,top,0])


def sector(r,h):
    yield from head(r,h)
    yield 'ishi',block(-.66,.66,0,.4,r-.66,r+.66)
    for s in (-1,1):
        yield 'knee',brace(0,h-1.8,r,s*r*.14,1.8)


def hall(r,h,n):
    stock = list(sector(r,h))
    for i in range(16):
        mat = turn(i,16)
        for role,m in stock:
            yield role,m.copy().apply_transform(mat)
        if i%4==0:
            continue
        for j in range(4):
            d = r-1.6-1.1*j
            l = d*tan(pi/16)-.13
            yield 'bench',block(-l,l,0,.5+(3-j)*.32,d-.51,d+.51).apply_transform(mat)
    yield from basket(r,h,n)


def members():
    yield 'clay',block(-40,40,-.55,0,-23,40)
    yield from hall(17,7,64)
    yield from hall(9,4,48)
    yield 'dais',trimesh.creation.revolve([[0,0],[3,0],[3,.45],[0,.45]],sections=32).apply_transform(
        trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    lodge = list(hall(8,4,32))
    for x,z in ((-29,-3),(29,-3),(0,29)):
        for role,m in lodge:
            yield role,m.copy().apply_translation([x,0,z])
