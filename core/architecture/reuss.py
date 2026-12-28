"""Reuss crossing: three 48 m through arches, Swiss covered bridge study."""
from core.architectural_geometry import extrude_profile
from .kigumi import block, _W


def rise(i):
    return 2 + .75*i*(8-i)


def scarf(i):
    """Vertical end cuts; opposing rebates locked by two folding oak wedges."""
    def blanks():
        lower = [(-3,-.6),(1,-.6),(1,0),(.2,0),(.2,-.2),(-.2,-.2),
                 (-.2,0),(-1,0),(-1,.6),(-3,.6)]
        yield 'heel',extrude_profile(lower,.72)
        yield 'toe',extrude_profile([(-x,-y) for x,y in lower],.72)
        for upper in (False,True):
            key = block(-.2,.2,-.2,.2,-.55,.55)
            mask = (key.vertices[:,1]<0)==upper
            key.vertices[mask,1] = .22*key.vertices[mask,2]
            yield 'oak',key
    for role,m in blanks():
        m.vertices[:,1] += rise(i)+(m.vertices[:,0]+3)*(rise(i+1)-rise(i))/6
        yield role,m.apply_translation((6*i-21,0,0))


def rake(x,a,b,z,width):
    m = block(x,x+6,0,width,z-.16,z+.16)
    m.vertices[:,1] += a+(b-a)*(m.vertices[:,0]-x)/6
    return m


def truss():
    for i in range(8):
        x = i*6-24
        yield from scarf(i)
        yield 'chord',block(x,x+6,-.6,0,-.36,.36)
        for side in (-1,1):
            a,b = (0,rise(i+1)) if i<4 else (rise(i),0)
            yield 'strut',rake(x,a,b,side*.52,.45)
    for i in range(9):
        x = i*6-24
        for side in (-1,1):
            z = side*.84
            yield 'hanger',block(x-.21,x+.21,-1.25,rise(i)+.9,z-.16,z+.16)
        for y in (rise(i),-.32,-.9):
            yield 'bolt',block(x-.1,x+.1,y-.1,y+.1,-1.14,1.14)


def roof_stock(x,length,y,d,side):
    m = block(x,x+length,y,y+d,min(0,side*4),max(0,side*4))
    m.vertices[:,1] -= .64*abs(m.vertices[:,2])
    return m


def gallery():
    for i in range(8):
        x = 6*i-24
        for j in range(11):
            z = (j-5)*.65
            yield 'joist',block(x,x+6,-.6,-.16,z-.13,z+.13)
        for j in range(24):
            u = x+j*.25
            yield 'board',block(u,u+.248,-.16,0,-3.6,3.6)
        yield 'tie',block(x-.17,x+.17,4.45,4.8,-3.55,3.55)
        yield 'king',block(x-.16,x+.16,4.8,6.65,-.16,.16)
        yield 'ridge',block(x,x+6,6.65,7,-.15,.15)
        for s in (-1,1):
            z = s*3.3
            yield 'post',block(x-.18,x+.18,0,4.45,z-.18,z+.18)
            yield 'plate',block(x,x+6,4.5,4.89,z-.16,z+.16)
            yield 'rail',block(x,x+6,1.24,1.4,z-.14,z+.14)
            for j in range(28):
                u = x+.2+j*.202
                yield 'wainscot',block(u,u+.19,0,1.24,z-.06,z+.06)
            for a,b in [(1.4,4.24),(4.24,1.4)]:
                yield 'lattice',rake(x,a,b,z,.21)
            for j in range(10):
                yield 'rafter',roof_stock(x+.6*j,.16,7,.22,s)
            for j in range(16):
                for k in range(20):
                    u = x+k*.3
                    m = block(u,u+.296,7.22,7.32,0,.25)
                    m.vertices[:,2] = s*.25*(j+(_W if s>0 else 1-_W))
                    m.vertices[:,1] -= .64*abs(m.vertices[:,2])
                    yield ('shake' if (k+3*j)%5 else 'larch'),m


def members():
    for mid in (-48,0,48):
        for role,m in gallery():
            yield role,m.apply_translation((mid,0,0))
        for z in (-5.4,5.4):
            for role,m in truss():
                if mid!=-48 and role in ('hanger','bolt') and m.centroid[0]<-23:
                    continue
                yield role,m.apply_translation((mid,0,z))
    for x in range(-72,73,6):
        yield 'transom',block(x-.25,x+.25,-1.2,-.6,-6.7,6.7)
        if x%48==24:
            for j in range(14):
                for k in range(8):
                    z = -7.2+k*1.8
                    w = 3.2-.1*j
                    yield 'ishi',block(x-w,x+w,-11+.7*j,-10.3+.7*j,z,z+1.79)
            for z in (-5.4,5.4):
                yield 'shoe',block(x-.8,x+.8,0,1.4,z-.36,z+.36)
    yield 'tie',block(71.83,72.17,4.45,4.8,-3.55,3.55)
    for z in (-3.3,3.3):
        yield 'post',block(71.82,72.18,0,4.45,z-.18,z+.18)
