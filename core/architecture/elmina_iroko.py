"""Elmina Iroko — speculative Ghanaian canoe congress and three launch sheds."""
from .woolhall import block, cut_stock


def spring(t=.09):
    """Flared twin toes separated by a transverse key driven through the cheeks."""
    xs = [-.72,-.5,-.42,-.12,0,.12,.42,.5,.72]
    zs = [-.6,-.32,.32,.6]
    def flare(m):
        for v in m.vertices:
            if v[1]==5 and abs(v[0])<.5:
                v[0] += t if v[0]>0 else -t
        return m
    yield 'pier',flare(cut_stock(xs,[0,5,5.7,6],zs,lambda i,j,k:
        not (j and k==1 and 2<=i<=5 or j==1 and i in (3,4))))
    yield 'heel',flare(cut_stock(xs,[5,5.7,6,7],zs,lambda i,j,k:
        j==2 or k==1 and i in (2,5)))
    yield 'key',flare(block(-.12,.12,5,5.7,-.88,.88))
    yield 'packer',block(-.12,.12,5.7,6,-.32,.32)


def canoe():
    # Develop each strake between common stations. The two ends narrow and lift.
    widths = [.32,.88,1.21,1.44,1.58,1.66,1.72,1.77,1.8]
    def loft(m):
        for v in m.vertices:
            q = (v[2]/12)**2
            v[0] *= 1-.935*q
            v[1] += .75+1.85*q*q
        return m
    for s in (-1,1):
        yield "stem",block(-.12,.12,2.42,5.2,*sorted((12*s,12.16*s)))
    for i in range(-24,24):
        z = i*.5
        yield 'keel',loft(block(-.32,.32,-.18,0,z,z+.5))
        for s in (-1,1):
            for j in range(8):
                m = block(*sorted((s*(widths[j]-.09),s*widths[j])),j*.25,(j+1)*.25,z,z+.5)
                m.vertices[m.vertices[:,1]>j*.25,0] += s*(widths[j+1]-widths[j])
                yield ('red','red','ink','cream','jade','gold','red','ink')[j],loft(m)
        if i%4==0 and abs(i)<20:
            w = 1.57*(1-.935*(z/12)**2)
            yield 'thwart',loft(block(-1.57,1.57,1.42,1.53,z,z+.32))
            yield 'bolster',block(-w,w,.36,.57+1.85*(z/12)**4,z-.1,z+.1)


def hall(rise):
    frame = list(spring())
    def vault(m):
        x = m.vertices[:,0]
        a = (x // .5)*.5
        m.vertices[:,1] += 7+rise*(1-(a*a+(x-a)*(2*a+.5))/100)
        return m
    for z in range(-30,31,3):
        for s in (-1,1):
            for role,m in frame:
                part = m.copy().apply_translation([s*10,0,z])
                if role=="heel":
                    top = part.vertices[:,1]==7
                    run = 10-abs(part.vertices[top,0])
                    part.vertices[top,1] += rise*(.195*run.clip(0,.5)+.185*(run-.5).clip(0))
                yield role,part
        for i in range(-20,20):
            yield 'rib',vault(block(i*.5,(i+1)*.5,0,.75,z-.29,z+.29))
        if abs(z)==30:
            yield 'lintel',block(-9.28,9.28,6.4,7,z-.3,z+.3)
            for i in range(-18,19):
                x = i*.5
                yield 'screen',block(x-.09,x+.09,7,7+rise*(1-((abs(x)+.09)/10)**2),z-.09,z+.09)
            for i in range(-20,20):
                for k in range(3):
                    a = z+(.3 if z>0 else -.51)
                    yield ('gold','jade','red','cream','ink')[(i+k)%5],vault(block(i*.5,(i+1)*.5,k*.25,(k+1)*.25,a,a+.21))
    for i in range(-20,20):
        x = i*.5
        yield 'purlin',vault(block(x+.16,x+.34,.75,1,-32,32))
        for j in range(128):
            z = -32+j*.5
            band = (abs(i+.5)+min(j%24,24-j%24))%12
            yield ('red' if band<2 else 'ink' if band<3 else 'palm'),vault(block(x,x+.5,1,1.18,z,z+.498))
    for s in (-1,1):
        for z in range(-30,30,3):
            yield 'girt',block(s*10-.23,s*10+.23,6.3,6.85,z+.6,z+2.4)
            for d in (-1,1):
                m = block(s*10-.12,s*10+.12,3.7,6.3,z+1.39,z+1.61)
                m.vertices[:,2] += d*(6.3-m.vertices[:,1])*.9/2.6
                yield 'brace',m
    for x in (-5,0,5):
        for s in (-1,1):
            yield 'way',block(x+s*.62-.12,x+s*.62+.12,0,.36,-45,30)
        for z in (-22,6):
            for role,m in canoe():
                yield role,m.apply_translation([x,0,z])


def members():
    yield 'sand',block(-39,39,-1,0,-31,34)
    yield 'sea',block(-39,39,-1,-.32,-49,-31)
    for x in (-24,0,24):
        for role,m in hall(15 if not x else 9):
            yield role,m.apply_translation([x,0,0])
