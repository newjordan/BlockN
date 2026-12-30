"""Vancouver Island, circa 1920. Imagined curved logging railway, not a survey
of Kinsol. Metres, Y up. Square drifts idealize the through fastenings.
"""
from math import sin, cos
from functools import lru_cache
from .woolhall import cut_stock, block
from .stave import _round_stock as rod

R = 190
STEP = 6/R
LEGS = (-2,-1,1,2)


def line(k,y):
    return k*(1.16+(48-y)*.078)


def lift(h,w=.12):
    """Paired girts housed 90 mm into four battered posts. Skew the entire
    bore, including its two exits, to the batter of the individual leg."""
    if not .08 <= w <= .18:
        raise ValueError('drift outside cheek allowance')
    a = w/2
    ys = [h+2.65,h+3-a,h+3+a,h+3.35]
    for k in LEGS:
        def rake(m):
            m.vertices[:,2] += line(k,m.vertices[:,1])
            return m
        yield 'fir', rake(cut_stock([-.36,-.27,.27,.36],[h,*ys,h+6],[-.36,-a,a,.36],
            lambda i,j,l: j in (0,4) or i==1 and not (j==2 and l==1)))
        yield 'drift',rake(block(-.72,.72,*ys[1:3],-a,a))
    edge = line(2,h+3)+.85
    zs = [-edge]+[line(k,h+3)+d for k in LEGS for d in (-a,a)]+[edge]
    for x in (-.56,.27):
        m = cut_stock([x,x+.29],ys,zs,lambda i,j,l:not(j==1 and l%2))
        for p in m.vertices:
            for k in LEGS:
                if abs(p[2]-line(k,h+3))<.2:
                    p[2] += line(k,p[1])-line(k,h+3)
                    break
        yield 'girt',m
    for side in (-1,1):
        x = side*.65
        for k in LEGS:
            for y in (h+.2,h+5.8):
                z = line(k,y)
                yield "cleat",block(x-.14-side*.15,x+.14-side*.15,y-.17,y+.17,z-.19,z+.19)
        for k in (-2,1):
            b,c = (k,k+1) if side==1 else (k+1,k)
            yield 'brace',rod((x,h+.2,line(b,h+.2)),(x,h+5.8,line(c,h+5.8)),.09)


def world(i,x,y,z):
    t = STEP*i
    return (x*cos(t)+(R-z)*sin(t),y,R+x*sin(t)-(R-z)*cos(t))


def floor(i):
    return 6*max(0,(abs(i)-3)*7//17)


def wedge(i,j,y,h,z,d):
    m = block(0,1,y,y+h,z,z+d)
    for p in m.vertices:
        p[:] = world(i if p[0]==0 else j,0,p[1],p[2])
    return m


@lru_cache(None)
def tier(h):
    return list(lift(h))


def bent(base):
    yield 'sleeper',block(-.6,.6,base-.6,base,-line(2,base)-.6,line(2,base)+.6)
    for h in range(base,48,6):
        for role,m in tier(h):
            yield role,m.copy()
    yield 'cap',block(-.56,.56,48,48.68,-3.6,3.6)


def members():
    for i in range(-20,21):
        base = floor(i)
        yield 'bank',wedge(i-.5,i+.5,-7,base+6.4,-37,74)
        for role,m in bent(base):
            x,y,z = m.vertices.T.copy()
            m.vertices[:] = list(zip(*world(i,x,y,z)))
            yield role,m
        if i==20:
            break
        for h in range(max(base,floor(i+1)),48,6):
            for k in (-2,2):
                for s in (-1,1):
                    def end(n,y):
                        return world(n,0,y,line(k,y)+s*.51)
                    yield 'wind',rod(end(i,h+3-s*2.8),end(i+1,h+3+s*2.8),.15)
        for s in (-1,1):
            for n in range(5):
                yield 'stringer',wedge(i,i+1,48.68,.78,s*(.42+n*.39)-.18,.36)
            yield 'guard',wedge(i,i+1,49.74,.25,s*1.32-.12,.24)
            yield 'rail',wedge(i,i+1,49.74,.19,s*.76-.045,.09)
            for n in range(6):
                yield 'walk',wedge(i,i+1,49.74,.1,s*(1.64+.28*n)-.13,.26)
            for n in range(2):
                j = i+n*.5
                yield 'stile',wedge(j,j+.025,49.46,1.54,s*3.28-.07,.14)
            for y in (50.34,51):
                yield 'fence',wedge(i,i+1,y,.13,s*3.28-.08,.16)
        for n in range(12):
            j = i+n/12
            yield 'tie',wedge(j,j+.052,49.46,.28,-3.48,6.96)
    # Creek through the lowest terrace, flowing between adjacent bents.
    for n in range(-37,37):
        yield 'creek',block(.65,4.35,-.6,-.45,n,n+1)
    # Uneven conifer line above the cut banks.
    from trimesh.creation import cone
    for i in range(-20,21):
        for j in (-2,-1,1,2,3):
            x,y,z = world(i,1.4*(-1)**j,floor(i)-.6,(13+6*abs(j))*(1 if j>0 else -1))
            height = 8+(i*i+j*13+i*j)%13
            yield 'bark',rod((x,y,z),(x,y+.85*height,z),.27)
            for n in range(6):
                m = cone(radius=2.6-.31*n,height=.32*height,sections=9)
                m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[x,y+(.18+.1*n)*height,z]
                yield ('pine','spruce','tip')[n//2],m
