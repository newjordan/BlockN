"""La Librairie des Cimes: rising book courts and an eight-cell cloister vault."""
from math import sin, cos, tan, pi
from .historic import hull
from .hortus import arcade, site
from .stone_routes import blocked


def librairie(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'
    oak,gold,paper = (117,59,38),(235,177,65),(251,232,188)

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),librairie=tag)

    def part(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),librairie=tag)
        c.placements[-1].material = (*color,255)

    def desk(u,t,y,s):
        for a in (-1,1):
            bed('leg',u,t+a*.87,y,.83,.22,.96)
            part('cheek',u+s*.3,t+a*1.05,y+.96,.58,.12,1.56,oak)
        part('desk',u,t,y+.96,1.2,2.2,.12,oak)
        bed('seat',u-s*1.22,t,y,.52,1.35,.53,cap)
        for j in range(2):
            h = y+1.36+.58*j
            part('shelf',u+s*.39,t,h,.41,2,.08,oak)
            for i in range(11):
                v = t+(i-5)*.17
                part('binding',u+s*.39,v,h+.08,.38,.15,.38+.04*(i%3),
                     [(164,43,48),(40,107,126),oak][(i+j)%3])
                part('gilt',u+s*.19,v,h+.18,.03,.15,.045,gold)
        part('folio',u-s*.19,t,y+1.08,.61,1.12,.09,(151,33,43))
        for a in (-1,1):
            part('leaflet',u-s*.19,t+a*.26,y+1.17,.55,.48,.055,paper)
            for i in range(5):
                part('ink',u+s*(.01-.085*i),t+a*.26,y+1.225,.025,.33,.012,oak)
        # Linked brass loops sag from the book clasp to the lower shelf.
        for i in range(9):
            f = i/8
            c.rib('window_tracery',[(x+u+s*(.36*f+.079*cos(j*pi/5)),
                    c.b+y+1.14+.23*f-.09*sin(pi*f)+.047*sin(j*pi/5),
                    z-t-.53+.04*(i%2)*sin(j*pi/5)) for j in range(10)],
                  .014,closed=True,librairie='chain')
            c.placements[-1].material = (*gold,255)

    bay = arcade(c,x,z,bed,'librairie')
    for t in (3,9,15):
        bed('bridge',0,t,-.6,6,6,.6,floor)
        bay(0,t,0)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*2.65,c.b-12,z-t,6,11.4,.7,.55,pi/2)
            bed('sill',s*2.7,t,0,.55,6,1,cap)
            desk(s*2,t,0,s)
    for level in range(3):
        t,y = 18+18*level,3*level
        bed('trunk',0,t+3,-12,6,6,12+y)
        for i in range(15):
            bed('step',0,t+.2+.4*i,y,6,.4,.2*(i+1),'approach_step')
        for s in (-1,1):
            for j in range(3):
                bed('cheekwall',s*2.76,t+1+j*2,y+j,.48,2,2,cap)
        y += 3
        bed('terrace',0,t+12,-12,18,12,y+12,floor)
        for v in (t+9,t+15):
            bay(0,v,y)
            for s in (-1,1):
                bay(s*6,v,y)
                for a in (-1,1):
                    desk(s*7.6,v+a*1.35,y,s)
                    c.window('clerestory_frame',x+s*8.94,c.b+y,z-v-a*1.36,2.72,6,.38,pi/2)
                bed('spur',s*9.6,v-2.58,-12,1.2,.84,y+16)
                c.spire(x+s*9.6,c.b+y+4,z-v+2.58,1.2,4)

    bed('podium',0,84,-12,24,24,21,floor)
    # Eight planar faces share the same pointed meridian and radial joint lines.
    half = 10*tan(pi/8)
    for k in range(8):
        a = k*pi/4
        def point(r,f,h):
            w = r*half*f/10
            return x+r*sin(a)+w*cos(a),c.b+h,z-84+r*cos(a)-w*sin(a)
        X,Y,Z = point(10,0,9)
        c.arch('nave_arcade',X,Y,Z,2*half,11,.86,.52,a)
        if k:
            c.window('clerestory_frame',X,Y,Z,2*half-1,10.5,.48,a,lights=3)
        for f in (-.5,.5):
            X,Y,Z = point(10,f,20)
            c.window('clerestory_frame',X,Y,Z,half,5,.65,a)
        X,Y,Z = point(10,1,9)
        bed('respond',X-x,z-Z,9,1.2,1.2,15.4)
        bed('spring',X-x,z-Z,24.4,1.55,1.55,.6,cap)
        c.spire(X,c.b+25,Z,1.52,7)
        profile = [(10-9.6*(i/32)**1.6,25+9*i/32) for i in range(33)]
        c.rib('cloister_rib',[point(r,1,h) for r,h in profile],.24,librairie=('radial',k))
        for j,ends in enumerate(zip(profile,profile[1:])):
            for i in range(8):
                stone = hull([point(r,b/4-1,h+d) for r,h in ends for b in (i,i+1) for d in (0,.32)])
                c.mesh('cloister_web',stone,construction='ashlar stack',course=j,unit='web',
                       librairie=('cell',k,j,i))
    bed('key',0,84,33.41,1.1,1.1,1.1,'vault_boss')
    c.spire(x,c.b+34.51,z-84,1.1,5)
    for s in (-1,1):
        for j in range(-2,3):
            desk(5*s,84+j*2.4,9,s)


def routes():
    for i in range(45):
        yield 0,-.2-.4*i,0
    for level in range(3):
        t,y = 18+18*level,3*level
        for i in range(15):
            yield 0,-t-.2-.4*i,y+.2*(i+1)
        for i in range(30):
            yield 0,-t-6.2-.4*i,y+3
        for v in (t+9,t+15):
            for i in range(-12,13):
                yield i/2,-v,y+3
    for i in range(41):
        yield 0,-72.2-.5*i,9
    for i in range(64):
        yield 3*cos(i*pi/32),-84+3*sin(i*pi/32),9


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))
