"""Røros Slede — imagined race courts under three flights of pine sails. Y up."""
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def runner(draw=0):
    """Twenty metre tie. Opposing 1:3 pin axes converge towards the front."""
    if not 0 <= draw <= 1:
        raise ValueError('pin stroke')
    for fork in (True,False):
        xs = ([-10] if fork else [])+[-1.5,-.82,-.58,.58,.82,1.5]+([] if fork else [10])
        def keep(i,j,k):
            a = i-int(fork)
            return a in (-1,5) or ((k!=1)==fork and not (j==1 and a in (1,3)))
        m = cut_stock(xs,[-.5,-.17,.17,.5],[-.48,-.19,.19,.48],keep)
        x,y,z = m.vertices.T
        for s in (-1,1):
            bore = (s*x>.5)&(s*x<1)
            x[bore] -= s*z[bore]/3
        yield 'fork' if fork else 'blade',m
    for s in (-1,1):
        m = block(s*.7-.12,s*.7+.12,-.17,.17,-.72,.72)
        m.vertices[:,2] -= 1.3*draw
        m.vertices[:,0] -= s*m.vertices[:,2]/3
        yield 'pin',m


def sled():
    for s in (-1,1):
        x = s*.71
        for i in range(-4,7):
            m = block(x-.08,x+.08,0,.16,i*.5,i*.5+.5)
            m.vertices[:,1] += .46*(m.vertices[:,2]-2).clip(0)**2
            yield 'ski',m
        for z in (-1.65,0,1.65):
            yield 'leg',block(x-.08,x+.08,.16,.72,z-.1,z+.1)
            yield 'rail',rod((x,.88,z),(x,1.46,z-.3),.065)
        yield 'gold',rod((x,1.46,-1.95),(x,1.46,1.35),.08)
    for i in range(16):
        yield 'seat',block(-.84,.84,.72,.88,i*.23-1.84,i*.23-1.62)


def hall(h):
    for i in range(96):
        yield 'board',block(-10,10,-.28,0,i*.5-24,i*.5-23.5)
    for x in range(-6,7,3):
        for z in range(-18,19,6):
            yield from place(sled(),x,z)
    for j in range(-8,9):
        z = 3*j
        for role,m in runner():
            yield role,m.apply_translation([0,h,z])
        for s in (-1,1):
            x = s*9
            yield 'mast',block(x-.43,x+.43,0,h-.5,z-.43,z+.43)
            yield 'knee',rod((x,h-5,z),(s*4,h-.5,z),.26)
            yield 'strut',rod((x,h+.5,z),(s*2,h+13,z),.23)
            yield 'strut',rod((s*2,h+.5,z),(s*6,h+6,z),.18)
            if j<8:
                for i in range(9):
                    yield 'red',block(x-.12,x+.12,0,h-3,z+i/3,z+i/3+.318)
                    yield 'lamp',block(x-.1,x+.1,h-3,h-.5,z+i/3,z+i/3+.27)
        yield 'king',block(-.26,.26,h+.5,h+20,z-.26,z+.26)
        for k in (6,13):
            yield 'collar',block(-8,8,h+k-.2,h+k+.2,z-.22,z+.22) if k==6 else block(-4,4,h+k-.2,h+k+.2,z-.22,z+.22)
    for tier,(w,b,y,rise) in enumerate(((12,6,h,6),(8,2,h+6,7),(4,0,h+13,7))):
        d = 27-tier
        for s in (-1,1):
            def point(t,z):
                return (s*(w+(b-w)*t),y+rise*t,z)
            for z in range(-24,25):
                yield 'rafter',rod(point(0,z),point(1,z),.17)
            for i in range(16):
                for j in range(-d,d):
                    m = block(i/16,(i+1)/16,.22,.4,j,j+1)
                    t,v,z = m.vertices.T
                    v[:] += y+rise*t
                    t[:] = s*(w+(b-w)*t)
                    if s>0:
                        m.invert()
                    yield 'snow' if i==0 else 'kawara',m
            yield 'gold',block(s*w-.12,s*w+.12,y-.25,y+.2,-d,d)
            for end in (-d,d):
                yield 'red',rod(point(0,end),point(1,end),.29)
                yield 'gold',rod(point(1,end),(s*(b-1),y+rise+2,end),.18)
        yield 'ridge',block(-.23,.23,y+rise,y+rise+.6,-d,d) if not b else block(b-.2,b+.2,y+rise-.2,y+rise+.2,-d,d)
        if b:
            yield 'ridge',block(-b-.2,-b+.2,y+rise-.2,y+rise+.2,-d,d)
    for s in (-1,1):
        for i in range(-31,32):
            x = i*.3
            top = (20-1.75*abs(x) if abs(x)<=2 else
                   13-(abs(x)-2)*7/6 if abs(x)<=6 else 12-abs(x))
            yield 'lamp' if i%4 else 'red',block(x-.14,x+.14,h+.5,h+top,s*24.6-.09,s*24.6+.09)


def members():
    for i in range(-2,3):
        yield from place(hall(17-4*abs(i)),i*30,abs(i)*17)
