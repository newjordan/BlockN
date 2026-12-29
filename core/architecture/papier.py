"""Moulin des Filigranes — rag stair, stamp battery and drying bridge."""
from math import pi, cos, sin
from core.architectural_geometry import extrude_profile
from .hortus import arcade, site as refectory_end
from .stone_routes import blocked


def site(c):
    x,z = refectory_end(c)
    return x+9.6,z


def papier(c):
    x,z = site(c)
    cap,floor = 'pier_capital','cloister_floor'
    brass,oak,blue = (226,151,54),(121,61,34),(47,148,169)

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),papier=tag)

    def part(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),papier=tag)
        c.placements[-1].material = (*color,255)

    bay = arcade(c,x,z,bed,'papier')
    for t in range(3,30,6):
        bay(0,t,0)
        bed('bridge',0,t,-.6,6,6,.6,floor)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*2.62,c.b-12,z-t,6,11.4,.76,.52,pi/2)
            bed('rail',s*2.6,t,0,.8,6,.84,cap)
            for a in (-2.3,2.3):
                part('rack',s*2.25,t+a,0,.14,.15,3.7,oak)
            for k in range(3):
                y = .95+k*.93
                part('line',s*2.25,t,y+.8,.1,4.7,.08,brass)
                for j in range(6):
                    v = t-1.85+j*.74
                    part('sheet',s*2.25,v,y,.05,.65,.8,(246,228-6*j,184))
                    part('clip',s*2.25,v,y+.73,.15,.09,.19,oak)

    # The return canal drops below the first bridge arcade at station 15.
    for j in range(43):
        t = 15.5+j
        y = min(0,-9+j)
        bed('channel',6,t,-12,2,1,12+y,floor)
        for s in (-1,1):
            bed('bank',6+s*1.29,t,-12,.58,1,13+y,cap)
        for a in (-.75,-.25,.25,.75):
            part(('race',j,a),6+a,t,y,.5,1,.54,blue)
            if j<9:
                part('foam',6+a,t+.44,y+.54,.5,.12,1,(127,207,216))
    for i in range(-12,8):
        for j in (-1,0,1):
            for a in (.25,.75):
                for b in (.25,.75):
                    part('river',i+a,13+b+j,-10,.5,.5,1.54,blue)
    for t in range(33,54,6):
        bed('hall',-2.29,t,-12,13.42,6,12,floor)
        bed('walk',8.29,t,-12,1.42,6,12,floor)
        for u in (-6,0,6):
            bay(u,t,0)
    for s in (-1,1):
        for t in range(30,55,6):
            bed('buttress',s*9.42,t,-12,.84,1,21)
            c.spire(x+s*9.42,c.b+9,z-t,1.7,6,'pinnacle')
            if t<54 and (s>0 or t>30):
                c.window('clerestory_frame',x+s*9,c.b,z-t-3,5.6,7.6,.42,pi/2,lights=3)
    for u in (-6,0):
        c.window('clerestory_frame',x+u,c.b,z-54,5.6,7.6,.42,lights=3)

    # Wheel and cams are extruded transverse to the race on a common axis.
    def radial(tag,u,width,a,profile,color):
        poly = [(r*cos(a)-q*sin(a),r*sin(a)+q*cos(a)) for r,q in profile]
        mesh = extrude_profile(poly,width)
        mesh.vertices = mesh.vertices[:,[2,1,0]]*[1,1,-1]+[x+u,c.b+2.25,z-39]
        c.mesh('bell_beam',mesh,papier=tag)
        c.placements[-1].material = (*color,255)

    for i in range(36):
        a = i*pi/18
        radial(('float',i),6,1.46,a,[(1.74,-.07),(2.23,-.07),(2.23,.07),(1.74,.07)],oak)
        for s in (-1,1):
            u = 6+s*.8
            radial(('rim',i,s),u,.14,a,[(r*cos(b),r*sin(b)) for r,b in
                   [(1.72,0),(2,0),(2,pi/18),(1.72,pi/18)]],brass)
            if not i%3:
                radial(('spoke',i,s),u,.14,a,[(0,-.09),(1.8,-.09),(1.8,.09),(0,.09)],oak)
    for u in (-8,2.6,4.6,7.4):
        bed('bearing',u,39,1 if u>4 else 0,.54,.8,1.06 if u>4 else 2.06,cap)
    for i in range(16):
        part(('axle',i),i-7.75,39,2.06,1,.38,.38,oak)
    for i in range(8):
        u = -7+1.2*i
        radial(('cam',i),u,.32,i*pi/4,[(0,-.13),(.86,-.13),(.86,.13),(0,.13)],brass)
        bed('pivot',u,40.2,0,.36,.45,3.11)
        part(('arm',i),u,40.7,3.11,.32,3.8,.32,oak)
        part(('pestle',i),u,42.36,1,.46,.46,2.11,brass)
        bed('vat',u,42.36,0,1.18,1.6,.68,cap)
        for a in (-.22,.22):
            part('pulp',u+a,42.36,.68,.44,1.3,.32,(225,201,154))
        for s in (-1,1):
            bed('lip',u+s*.515,42.36,.68,.15,1.6,.55)
            bed('lip',u,42.36+s*.725,.68,.88,.15,.55)
    for k in range(4):
        y,t = -2*k,33+6*k
        bed('landing',-11,t-2,-12,4,2,12+y,floor)
        bed('pool',-18,t,-12,10,6,12+y,floor)
        for j in range(10):
            level = y-.2*(j+1) if k<3 else y
            bed('step',-11,t-.8+.4*j,-12,4,.4,12+level,'approach_step')
        for s in (-1,1):
            bed('curb',-18+3.8*s,t+.5,y,.4,4,.75,cap)
            bed('curb',-18,t+.5+s*1.8,y,7.2,.4,.75,cap)
        for i in range(8):
            for j in range(4):
                u,v = -21.15+i*.9,t-.7+j*.8
                for a in (-.225,.225):
                    part(('soak',k,i,j,a),u+a,v,y,.45,.8,.54,blue)
                if (i+j)%3:
                    part('rag',u,v,y+.54,.69,.54,.08,[(166,63,51),(225,192,133)][j%2])


def routes():
    for j in range(70):
        yield 0,-.25-.5*j,0
    for j in range(22):
        yield -.25-.5*j,-31,0
    for k in range(4):
        for j in range(15):
            yield -11,-30.2-6*k-.4*j,-2*k-(.2*max(0,j-4) if k<3 else 0)
        for j in range(23):
            yield -11.25-.5*j,-31-6*k,-2*k
    for j in range(17):
        yield -8.25+.5*j,-34.5,0
    for j in range(36):
        yield -8.55,-34.75-.5*j,0
    for j in range(24):
        yield -8.5+.5*j,-46,0
def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    groups = {}
    for u,v,y in routes() if samples is None else samples:
        groups.setdefault((u//6,v//6),[]).append((u,v,y+12))
    lo,hi = local.min(1),local.max(1)
    for (i,j),points in groups.items():
        mask = ((lo[:,0]<=6*i+6.001)&(hi[:,0]>=6*i-.001)&
                (lo[:,2]<=6*j+6.001)&(hi[:,2]>=6*j-.001))
        yield from blocked(local[mask],points)
