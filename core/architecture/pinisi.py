"""Seven winds: imagined Sulawesi shipwrights' assembly palace. Metres, Y up."""
from math import pi, sin
from .kigumi import block
from .woolhall import cut_stock, brace
from .garan import place


def partners(head):
    """Two pairs of continuous fork beams nip the rebated mast at each lookout.

    Each beam splits away from its mate beyond the mast shoulders to land
    on widely spaced posts. Drive two square pins normal to the cheeks.
    """
    xs = [-.5,-.31,-.19,.19,.31,.5]
    zs = [-.5,-.25,.25,.5]
    ys = [4,12,12.34,12.46,12.8,20,20.34,20.46,20.8,22,23,24,25,head]
    def keep(i,j,k):
        return j>=8 or j%4==0 or k==1 and not (j%4==2 and i in (1,3))
    yield 'mast',cut_stock(xs,ys,zs,keep)
    for h in (12,20):
        for s in (-1,1):
            m = cut_stock([-7,*xs,7],[h,h+.34,h+.46,h+.8],
                          sorted([s*.25,s*.55]),lambda i,j,k: j!=1 or i not in (2,4))
            x,y,z = m.vertices.T
            z += s*2.6*((abs(x)-.5).clip(min=0)/6.5)
            yield 'fork',m
        for x in (-.25,.25):
            yield 'peg',block(x-.06,x+.06,h+.34,h+.46,-.78,.78)


def canvas(s,u,v,head):
    """Projected sail grid, with a taut perimeter and parabolic belly."""
    reach = (11 if s>0 else 8)*(1-.75*v)
    low = 23+u*(2 if s>0 else 4)
    return s*(.6+reach*u), low*(1-v)+(head-1-4*u)*v, -32*u*(1-u)*v*(1-v)


def sail(s,head):
    for i in range(24):
        for j in range(40):
            m = block(0,1,0,1,-.035,.035)
            for p in m.vertices:
                x,y,z = canvas(s,(i+(p[0] if s>0 else 1-p[0]))/24,(j+p[1])/40,head)
                p[:] = x,y,z+p[2]
            role = 'ochre' if i in (0,23) or j in (0,39) else 'linen'
            if abs(j-17)+abs(i-12)<8 or j in (4,5,33):
                role = 'madder'
            yield role,m
    for v in (0,1):
        x,y,_ = canvas(s,1,v,head)
        m = block(*sorted([s*.5,x]),-.13,.13,-.13,.13)
        a = canvas(s,0,v,head)[1]
        m.vertices[:,1] += a+(y-a)*(m.vertices[:,0]-s*.6)/(x-s*.6)
        yield 'yard',m


def tower(head):
    yield from partners(head)
    for s in (-1,1):
        yield from sail(s,head)
    for h,base in ((12,4),(20,13)):
        for s in (-1,1):
            for t in (-1,1):
                x,z = 6.6*s,2.84*t
                yield 'post',block(x-.3,x+.3,base,h,z-.3,z+.3)
                knee = brace(x,h-2,z,-s*1.9,2)
                knee.vertices[:,2] -= t*.38*(knee.vertices[:,1]-h+2)
                yield 'knee',knee
            for i in range(41):
                x = s*(.5+.18*i)
                yield 'board',block(*sorted([x,x+s*.18]),h+.8,h+1,-4,4)
            for t in (-1,1):
                if s==1:
                    yield 'board',block(-.5,.5,h+.8,h+1,*sorted([t*.5,t*4]))
                z = t*3.8
                yield 'rail',block(*sorted([0,7.8*s]),h+2,h+2.14,z-.1,z+.1)
                for j in range(26):
                    x = s*(.15+.3*j)
                    yield 'spindle',block(x-.05,x+.05,h+1,h+2,z-.05,z+.05)


def lodge():
    """Long stilt hall with stepped plank gables and three oversailing roofs."""
    for i in range(-8,9):
        z = i*3
        for s in (-1,1):
            for r,h in ((8,13),(5,18),(2,23)):
                x = s*r
                yield 'post',block(x-.22,x+.22,4,h+1.8,z-.22,z+.22)
                yield 'knee',brace(x,h-1.4,z,-s*1.3,4.98)
                m = block(*sorted([x+s*1.6,x-s*(3 if r>2 else 2)]),h-.36,h,z-.14,z+.14)
                m.vertices[:,1] += (r+1.6-abs(m.vertices[:,0]))*1.35
                yield 'rafter',m
        yield 'tie',block(-8,8,11,11.42,z-.22,z+.22)
    for r,h in ((8,13),(5,18),(2,23)):
        for s in (-1,1):
            for i in range(12):
                step = (4.6 if r>2 else 3.6)/12
                x = r+1.6-i*step
                for j in range(140):
                    z = -28+.4*j
                    m = block(*sorted([s*x,s*(x-step)]),h,h+.13,z,z+.4)
                    m.vertices[:,1] += (r+1.6-abs(m.vertices[:,0]))*1.35
                    yield 'kawara',m
            for j in range(2*r*5):
                x = -r+.2*j
                yield 'gable' if j%4 else 'ochre',block(x,x+.19,h-1,h+1.35*(r+1.5-abs(x+.1)),24.23*s-.08,24.23*s+.08)


def members():
    yield 'lagoon',block(-111,111,-1,0,-48,90)
    for x in range(-96,97,4):
        for z in range(-28,81,4):
            yield 'pile',block(x-.28,x+.28,0,3.3,z-.28,z+.28)
        yield 'sill',block(x-.32,x+.32,3.3,3.8,-30,82)
    for i in range(400):
        for j in range(-6,6):
            yield 'deck',block(16*j,16*j+16,3.8,4,-30+.28*i,-29.72+.28*i)
    for j in range(-3,4):
        yield from place(tower(66-7*abs(j)),27*j,8*abs(j)-20)
        yield from place(lodge(),27*j,42+3*abs(j))
    for j in range(20):
        yield 'tread',block(-11,11,0,4-.2*j,-30.5-.5*j,-30-.5*j)
