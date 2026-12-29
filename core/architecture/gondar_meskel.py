"""Meskel — imagined Ethiopian highland church, two juniper cones over painted walks."""
from math import cos, sin, pi, tan
from .kigumi import block
from .woolhall import cut_stock
from .samoa_malae import flare

N = 48
W = tan(pi/N)
ROOFS = ((2,16,30,.8),(14,30,19,.45))


def scarf(a,b,peak,pitch):
    """Cranked seam returns twice. Two cross pins and one normal-to-plan key.
    Cut before vertical shear so shoulders remain plumb in both roofs.
    """
    c = (a+b)/2
    xs = [-.36,-.085,.085,.36]
    ys = [-1,-.78,-.59,-.41,-.22,0]
    zs = [a,c-2,c-1.4,c-1.28,c-1.16,c-.12,c+.12,c+1.16,c+1.28,c+1.4,c+2,b]
    def slope(m):
        m.vertices[:,1] += peak-pitch*m.vertices[:,2]
        return m
    for upper,role in enumerate(('heel','head')):
        def keep(i,j,k):
            if (k in (2,3,7,8) and j==2) or (k==5 and i==1):
                return False
            return (j >= (0,4,4,2,2,3,3,3,1,1,5)[k]) == upper
        yield role,slope(cut_stock(xs,ys,zs,keep))
    for k in (2,7):
        yield 'pin',slope(block(-.54,.54,*ys[2:4],*(zs[k],zs[k+2])))
    yield 'key',slope(block(-.085,.085,-1.25,0,*zs[5:7]))


def panel(l,r,h,t,u,v,pitch=0):
    m = flare(block(l*W,r*W,h,h+t,u,v))
    m.vertices[:,1] -= pitch*m.vertices[:,2]
    return m


def bay(i):
    for a,b,peak,p in ROOFS:
        # Omit alternate inner spokes near the apex, where stock would clash.
        if a>2 or not i%2:
            yield from scarf(a if a>2 else 3,b,peak,p)
        for j in range(2*(b-a)):
            u = a+j/2
            yield 'deck',panel(-1,1,peak,.16,u,u+.5,p)
            for k in range(6):
                role = ('hay','reed','hay','ochre','reed')[(i+3*j+2*k)%5]
                yield role,panel(k/3-1,(k+1)/3-1,peak+.16,.38+.06*(j%2),u,u+.5,p)
        for u in ((3,8,13) if a==2 else (16,20,27)):
            h = peak-p*(u+.6)-1.65
            beam = panel(-1,1,h,.65,u,u+.6)
            x,y,z = beam.vertices.T
            y[y>h] += p*(u+.6-z[y>h])
            yield 'beam',beam
            if u!=3 or not i%2:
                yield 'post',panel(-.46,.46,0,h,u,u+.6)
                for j in range(6):
                    yield 'gold' if j%2 else 'red',panel(-.47,.47,h-.3-j*.23,.13,u+.6,u+.65)
            if u in (8,20) and i%12 not in (0,1,11):
                yield 'blue',panel(-1,1,0,h,u+.65,u+.85)
                # Tessellated processional crosses on the outward face.
                for row in range(int(h//3)):
                    for j in range(7):
                        for k in range(7):
                            if j==3 or k==3 or {abs(j-3),abs(k-3)}=={1,2}:
                                yield 'gold' if j==3 or k==3 else 'red',panel(
                                    .26*(k-3.5),.26*(k-2.5),row*3+.28+j*.35,.35,u+.85,u+.89)
    for j in range(30):
        yield 'board' if (i+j)%2 else 'tread',panel(-1,1,-.17,.17,.2+j,1.2+j)
    for j in range(9):
        yield 'ishi',panel(-1,1,-5+j*.54,.54,.2,36-.7*j)
    yield 'cap',panel(-1,1,28.4,.54,.2,2)
    for j in range(10):
        yield 'reed',panel(-1,1,28.94+.34*j,.34,.2,2-.19*j)


def members():
    yield 'mast',block(-.19,.19,-5,36,-.19,.19)
    for y,w in ((33,.95),(34.4,2),(35.6,.95)):
        for s in (-1,1):
            yield 'gold',block(*sorted((s*.19,s*w)),y,y+.34,-.18,.18)
    for i in range(N):
        angle = 2*pi*i/N
        for role,m in bay(i):
            x,_,z = m.vertices.T
            x[:],z[:] = cos(angle)*x-sin(angle)*z,sin(angle)*x+cos(angle)*z
            yield role,m
