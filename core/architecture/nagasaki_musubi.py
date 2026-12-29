"""Nagasaki Musubi — imagined two-level lantern knot. Y up in metres."""
import numpy as np
import trimesh
from .bonsho import rod
from .garan import place
from .otaru_fune import exchange
from .woolhall import block, cut_stock

# Invert horizontal chainage so that the puppets don't bunch at the turns.
T = np.linspace(0,2*np.pi,16385)
S = np.r_[0,np.cumsum(np.hypot(np.diff(52*np.sin(T)),np.diff(23*np.sin(2*T))))]
L = S[-1]
N = 1152


def route(s):
    t = np.interp(np.asarray(s)%L,S,T)
    p = np.stack([52*np.sin(t),10+5*np.cos(t),23*np.sin(2*t)],axis=-1)
    return p,np.arctan2(52*np.cos(t),46*np.cos(2*t))


def saddle(depth,taper=.06):
    """Paired fork heads capture a transverse hinoki cap. Z-driven oak keys."""
    xs = [-4,-3.6,-3.1,-2.9,-2.4,2.4,2.9,3.1,3.6,4]
    ys = [-1.8,-1.48,-1.26,-.95]
    def rake(m):
        x,y,z = m.vertices.T
        mask = y==-1.26
        y[mask] += taper*z[mask]
        return m
    yield 'capbeam',rake(cut_stock(xs,ys,[-.32,.32],lambda i,j,k: j!=1 or i not in (2,6)))
    for a in (-3,3):
        m = cut_stock([a-.6,a-.1,a+.1,a+.6],[-depth,*ys],[-.58,-.32,.32,.58],
                      lambda i,j,k: j==0 or (k!=1 and not (i==1 and j==2)))
        yield 'fork',rake(m)
        yield 'kusabi',rake(block(a-.1,a+.1,-1.48,-1.26,-.85,.85))


def pose(stock,p,angle):
    mat = trimesh.transformations.rotation_matrix(angle,[0,1,0])
    mat[:3,3] = p
    for r,m in stock:
        yield r,m.apply_transform(mat)


def bridge():
    stations = np.arange(N+1)*L/N
    points,angles = route(stations)
    lateral = np.column_stack([np.cos(angles),0*angles,-np.sin(angles)])
    # Bowstring sides carry the unobstructed upper crossing between bents.
    for side in (-1,1):
        for k in range(-48,49,4):
            q = points[k%N]+side*3.23*lateral[k%N]
            top = q+[0,5*(1-(k/48)**2),0]
            foot = q-[0,.55,0]
            yield 'hanger',rod(foot,top,.105)
            if k>-48:
                yield 'arch',rod(prev,top,.234)
                yield 'web',rod(prev,foot,.093)
            prev = top
    for i in range(N):
        # Match the four corners of each plank end to the next station plane.
        def sweep(a,b,h,k,n):
            m = block(a,b,h,k,0,1)
            x,y,z = m.vertices.copy().T
            j = i+n*z.astype(int)
            m.vertices[:] = points[j]+lateral[j]*x[:,None]+y[:,None]*[0,1,0]
            return m
        yield 'plank',sweep(-4,4,-.2,0,1)
        if i%4:
            continue
        for a in (-3,-1,1,3):
            yield 'stringer',sweep(a-.21,a+.21,-.95,-.2,4)
        p = points[i]
        for s in (-1,1):
            a = s*3.76
            for h in (.42,1.2):
                yield 'rail',sweep(a-.08,a+.08,h,h+.14,4)
            q = p+a*lateral[i]
            high = i%24==0
            yield 'newel',block(-.1,.1,0,3 if high else 1.4,-.1,.1).apply_translation(q)
            if high:
                for j in range(9):
                    w = .42-.009*(j-4)**2
                    h = 3+.12*j
                    yield 'fire' if j%2==0 else 'silk',block(-w,w,h,h+.12,-w,w).apply_translation(q)
                yield 'gold',block(-.19,.19,4.08,4.23,-.19,.19).apply_translation(q)
        if i%24==0 and min(i,N-i)>=48:
            yield from pose(saddle(p[1]+2),p,angles[i])
            for s in (-1,1):
                yield 'knee',rod(p+s*3*lateral[i]-[0,3.7,0],p-s*2*lateral[i]-[0,1.8,0],.16)


def puppet(j,colour):
    yield 'wand',rod([0,-2.65,0],[0,0,0],.064)
    for k in range(-4,5):
        w = (1-.024*k*k)*min(1,(26-j)/6)
        m = trimesh.creation.cylinder(radius=w,height=.19,sections=16)
        yield 'gold' if k in (-3,3) else colour,m.apply_translation([0,0,k*.19])
    yield 'fin',block(-.08,.08,.15,1.35-.035*j,-.35,.1)
    if j==0:
        yield 'jaw',block(-.72,.72,-.5,.24,.6,2)
        yield 'lip',block(-.76,.76,-.84,-.67,.6,2.1)
        for s in (-1,1):
            yield 'horn',rod([s*.55,.6,0],[s*1.15,2,-.86],.13)
            yield 'eye',block(s*.64-.24,s*.64+.24,.28,.75,.61,.99)
            yield 'pupil',block(s*.64-.11,s*.64+.11,.4,.68,.99,1.04)
            yield 'whisker',rod([s*.65,0,1.7],[s*2.3,.8,1.42],.05)
            yield 'fang',block(s*.55-.1,s*.55+.1,-.66,-.5,1.72,1.94)


def track(i,phase):
    team,j = divmod(i,25)
    p,a = route((phase+team*.5)*L+19-1.77*j)
    p[...,1] += 3.5+.67*np.sin(2*np.pi*(8*phase-j/9))
    return p,a


def parade():
    for i in range(50):
        yield from pose(puppet(i%25,'jade' if i<25 else 'scarlet'),*track(i,0))


def members():
    yield 'sea',block(-61,61,-2,-1,-32,32)
    yield from bridge()
    for s in (-1,1):
        x = 33*s
        for r,m in place(exchange(4),x,0):
            yield 'kawara' if r=='snow' else r,m
        for j in range(88):
            u = x-11+.25*j
            yield 'jetty',block(u,u+.25,-.5,-.2,-8,8)
        for u in range(-10,11,4):
            yield 'sill',block(x+u-.3,x+u+.3,-.91,-.5,-8,8)
            for z in (-7,0,7):
                yield 'foot',rod([x+u,-2,z],[x+u,-.91,z],.42)
    yield from parade()
