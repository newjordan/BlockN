"""Sighet winter carillon court, imagined Maramureș oak carpentry. Y up, m."""
from .kigumi import block
from .woolhall import cut_stock
from .taketa_akari import turn, sector


def course():
    """Drop the two double-ended tails into blind sliding sockets from above."""
    for s in (-1,1):
        m = cut_stock([-5.1,-4.6,4.6,5.1],[0,.5],[-.3,-.14,.14,.3],
                      lambda i,j,k: i==1 or k==1)
        v = m.vertices
        v[abs(v[:,0])>5,2] *= .24/.14
        yield 'tail',m.apply_translation((0,0,s*4.9))
        zs = [-5.2,-5.04,-4.76,4.76,5.04,5.2]
        m = cut_stock([4.6,5.1,5.2],[0,.5],zs,lambda i,j,k: i or k not in (1,3))
        v = m.vertices
        for z in (-4.9,4.9):
            sel = (v[:,0]==5.1)&(abs(v[:,2]-z)<.2)
            v[sel,2] = z+(v[sel,2]-z)*.24/.14
        yield 'socket',turn(m,6 if s<0 else 0)


def yoke():
    xs = [-4.9,-2.8,-2.4,-.2,.2,2.4,2.8,4.9]
    yield 'yoke',cut_stock(xs,[0,.8],[-.4,-.18,.18,.4],lambda i,j,k: not(i%2 and k==1))
    for x in (-2.6,0,2.6):
        h = cut_stock([-.34,-.2,-.11,.11,.2,.34],[-.45,0,.8,1.04,1.35],[-.3,-.18,.18,.3],
                      lambda i,j,k: not j or (1<=i<=3 and k==1 and not (i==2 and j==2)))
        key = block(-.11,.11,.8,1.04,-.69,.69)
        for role,m in [('strap',h),('wedge',key)]:
            v = m.vertices
            top = v[:,1]==1.04
            v[top,1] += .18*v[top,2]
            yield role,m.apply_translation((x,0,0))


def bell():
    for i in range(12):
        for a,b,y,d in [(.01,.54,-.58,0),(.54,.68,-.58,-.32),(.68,.76,-.9,-.91),
                         (.76,.86,-1.81,-.32),(.86,1.1,-2.13,-.2),(1.1,1.18,-2.33,0)]:
            yield 'lip' if a>=.86 else 'bronze',turn(sector(a,b,y,.13,-1,1,d),i)
    yield 'clapper',block(-.08,.08,-2.55,-.58,-.08,.08)
    yield 'gold',block(-.17,.17,-2.84,-2.55,-.17,.17)


def roof(r,tip,y,rise,n,width):
    for i in range(n):
        a = r+(tip-r)*i/n
        b = r+(tip-r)*(i+1)/n
        w = max(3,round(width*a/r))
        for j in range(w):
            tile = block(b,a,y,y+.12,-1+2*j/w,-1+2*(j+1)/w)
            v = tile.vertices
            v[:,2] *= v[:,0]
            v[v[:,0]==b,1] += rise/n
            for k in range(4):
                yield ('snow' if i==0 else ('slate' if (i+j)%3 else 'blue')),turn(tile.copy(),3*k)
        y += rise/n


def tower(h):
    stock = list(course())
    for i in range(2*(h-5)):
        for role,m in stock:
            yield role,m.copy().apply_translation((0,5+i*.5,0))
    for i in range(52):
        for level in (5,h+.3):
            yield 'board',block(-5.2+.2*i,-5+.2*i,level-.3,level,-5.2,5.2)
    for k in range(4):
        for z in (-4.25,-2,2):
            yield 'pier',turn(block(3.8,4.7,0,4.7,z-.45,z+.45),3*k)
        yield 'rail',turn(block(4.6,5.1,h+1.4,h+1.6,-4.6,4.6),3*k)
        for j in range(31):
            z = -4.5+.29*j
            yield 'picket',turn(block(4.78,4.92,h+.3,h+1.4,z,z+.13),3*k)
        yield 'post',turn(block(4.25,4.95,h+.3,h+7,4.25,4.95),3*k)
        yield 'header',turn(block(4.25,4.95,h+7,h+7.6,-4.95,4.25),3*k)
        for role,m in roof(1.44,.06,h+7.9,6,15,10):
            yield role,turn(m.apply_translation((4.6,0,4.6)),3*k)
    for z in (-2.9,0,2.9):
        for s in (-1,1):
            yield 'jamb',block(*sorted([4.25*s,4.95*s]),h+.3,h+5,z-.4,z+.4)
            yield 'capital',block(*sorted([4.25*s,4.95*s]),h+5.8,h+7,z-.4,z+.4)
        for role,m in yoke():
            yield role,m.apply_translation((0,h+5,z))
        for x in (-2.6,0,2.6):
            for role,m in bell():
                yield role,m.apply_translation((x,h+5,z))
    yield from roof(7.6,5.2,h-3,3,10,48)
    yield 'deck',block(-6.04,6.04,h+7.6,h+7.9,-6.04,6.04)
    yield from roof(3.16,.13,h+7.9,h*.84,52,32)
    top = h*1.84+7.9
    yield 'gold',block(-.13,.13,top,top+3,-.13,.13)
    yield 'gold',block(-1,1,top+1.8,top+2,-.12,.12)


def walk():
    for j in range(48):
        yield 'board',block(5.2+j*.2,5.4+j*.2,-.24,0,-2,2)
    for s in (-1,1):
        for x in (6,8,10,12,14):
            yield 'post',block(x-.18,x+.18,0,4,s*1.6-.18,s*1.6+.18)
        yield 'rail',block(5.2,14.8,4,4.12,s*1.6-.22,s*1.6+.22)
        for j in range(60):
            m = block(5.2+j*.16,5.36+j*.16,5.94,6.1,*sorted([0,s*2.4]))
            m.vertices[:,1] -= abs(m.vertices[:,2])
            yield 'blue',m


def members():
    yield 'snow',block(-32,32,-1,-.24,-12,52)
    for x,z,h in [(0,0,31)]+[(s*20,z,h) for s in (-1,1) for z,h in [(0,23),(20,17),(40,12)]]:
        yield 'plinth',block(x-5.2,x+5.2,-.24,0,z-5.2,z+5.2)
        for role,m in tower(h):
            yield role,m.apply_translation((x,0,z))
        if z==40:
            continue
        directions = (0,6) if x==0 else (3,)
        for i in directions:
            for role,m in walk():
                yield role,turn(m,i).apply_translation((x,0,z))
