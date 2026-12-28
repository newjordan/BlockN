"""Fale tele study: two radial ends around a three-mast council floor."""
from math import cos, sin, pi
import trimesh
from .kigumi import block
from .woolhall import cut_stock


def capital():
    """Split head; two closed sennit bands return through separate eyes."""
    yield 'fork',cut_stock([-.42,-.21,.21,.42],[.3,4.68,4.76,5,5.58],
        [-.36,-.26,-.18,.18,.26,.36],lambda i,j,k: not (
            (j==1 and k in (1,3)) or (j==3 and i==1)))
    yield 'saddle',block(-.21,.21,5,5.65,-.86,.86)
    for z in (-.22,.22):
        yield 'sennit',cut_stock([-.5,-.42,-.21,.21,.42,.5],
            [4.68,4.76,5.58,5.65,5.73],[z-.04,z+.04],
            lambda i,j,k: i in (0,4) or j==0 or (j==2 and i in (1,3)) or (j==3 and i in (1,2,3)))


def plan(t,r):
    """Continuous station coordinates: two semicircles and two straight runs."""
    t %= 72
    s = 1 if t<36 else -1
    t %= 36
    if t>=24:
        return s*(12-2*(t-24)),s*r,pi/2+(s<0)*pi
    a = (t-12)*pi/24
    return s*(12+r*cos(a)),s*r*sin(a),a+(s<0)*pi


def elevation(r):
    # Flat bearing course above the fork; straight chords between rib stations.
    def node(k):
        return 5.65+13*(1-(k/30)**2) if k<=30 else 5.65-.9*(k-31)
    k = int(r/.6)
    return node(k)+(r/.6-k)*(node(k+1)-node(k))


def panel(i,j,a,b,h,d,roof=True):
    m = block(a,b,h,h+d,i,j)
    for v in m.vertices:
        r,y,t = v
        x,z,_ = plan(t,r)
        v[:] = x,y+(elevation(r) if roof else 0),z
    return m


def members():
    for i in range(72):
        x,z,a = plan(i,18)
        mat = trimesh.transformations.rotation_matrix(-a,[0,1,0])
        mat[:3,3] = [x,0,z]
        for role,m in capital():
            yield role,m.apply_transform(mat)
        yield 'ishi',block(-.59,.59,0,.3,-.59,.59).apply_transform(mat)
        for k in range(9):
            yield 'coral',panel(i,i+1,.4+2.2*k,2.6+2.2*k,-1,1,False)
            yield 'mat' if (i+k)%2 else 'rush',panel(i,i+1,.4+1.8*k,2.2+1.8*k,0,.04,False)
        for k in range(1,32):
            r = .6*k
            w = .065
            yield 'rib',panel(i,i+w,r,r+.6,0,.3)
            if k%2==0:
                for off in (-.12,0,.12):
                    yield 'bundle',panel(i,i+1,r+off-.06,r+off+.06,.3,.49)
            for n in range(6):
                yield ('palm' if (n+3*k+i)%5 else 'leaf'),panel(
                    i+n/6,i+(n+1)/6,r,r+.6,.49,.77+.04*(k%2))
    yield 'coral',block(-12,12,-1,0,-.4,.4)
    yield 'mat',block(-12,12,0,.04,-.4,.4)
    for x in (-12,12):
        for y,h,r,role in [(-1,1,.4,'coral'),(0,.04,.4,'mat'),(18.65,.95,.85,'crest')]:
            m = trimesh.creation.cylinder(r,h,sections=48)
            m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
            yield role,m.apply_translation([x,y+h/2,0])
    yield 'crest',block(-12,12,18.65,19.6,-.6,.6)
    yield 'ridge',block(-12.6,12.6,18,18.65,-.6,.6)
    for x in (-12,0,12):
        yield 'mast',block(x-.55,x+.55,.04,18,-.55,.55)
        for y in (1,14,17):
            for k in range(6):
                h = y+k*.1
                yield 'binding',cut_stock([x-.6,x-.55,x+.55,x+.6],[h,h+.08],
                    [-.6,-.55,.55,.6],lambda i,j,k: i!=1 or k!=1)
