"""Korčula Galija — imagined Adriatic guild slips, metres, Y up."""
from math import pi, cos, sin, copysign
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock


def keel(count=9, rake=.32):
    """Lower tongue at stern, upper at bow. Opposed square bores drift apart upward."""
    for i in range(count):
        c = 6*i-3*(count-1)
        zs = ([-4,-3.56,-3.34,-2.66,-2.44,-2] if i else [-3])
        zs += [2,2.44,2.66,3.34,3.56,4] if i<count-1 else [3]

        def keep(a,b,d):
            z = (zs[d]+zs[d+1])/2
            if abs(z)<2:
                return True
            return b==(z>0) and not (a==1 and .3<abs(abs(z)-3)<.6)

        m = cut_stock([-.43,-.15,.15,.43],[-.45,0,.45],zs,keep)
        for p in m.vertices:
            if 2<abs(p[2])<4 and abs(p[2])!=3:
                offset = p[2]-copysign(3,p[2])
                p[2] += copysign(.32,offset)*p[1]
        yield 'oak' if i%2 else 'heart',m.apply_translation([0,0,c])
        if i<count-1:
            for s in (-1,1):
                dog = block(-.15,.15,-.59,.59,-.11,.11)
                dog.vertices[:,2] += c+3+s*(.45+rake*dog.vertices[:,1])
                yield 'dog',dog


def shell(side,t,z):
    taper = 1-(z/28)**4
    return side*(.43+4.2*sin(t*1.38)*taper),1.5+4.3*t*t+2.1*(z/27)**6,z


def galley():
    for role,m in keel():
        yield role,m.apply_translation([0,1.3,0])
    for j in range(-13,14):
        z = 2*j
        yield 'crib',block(-1.1,1.1,0,.85,z-.25,z+.25)
        x,y,_ = shell(1,.91,z)
        yield 'bench',block(-x,x,y-.16,y,z-.25,z+.25)
    for s in (-1,1):
        for j in range(55):
            z = j-27
            for k in range(10):
                yield 'rib',rod(shell(s,k/10,z),shell(s,(k+1)/10,z),.115)
        for j in range(27):
            for k in range(10):
                m = block(.11,.22,k/10,(k+1)/10,2*j-27,2*j-25)
                for p in m.vertices:
                    x,y,z = shell(s,p[1],p[2])
                    p[:] = x+s*p[0],y,z
                if s<0:
                    m.invert()
                yield ('gold' if k==9 else 'lagoon' if k>6 else 'clinker'),m
    for s in (-1,1):
        yield 'stem',rod((0,1.3,s*27),(0,9,s*29),.46)
        yield 'gold',rod((0,9,s*29),(0,9.6,s*29),.59)


def vault(a,b,r,d,z,w,h):
    m = block(a,b,r,r+d,z,z+w)
    for p in m.vertices:
        t,radius,_ = p
        p[:2] = radius*sin(t),h+radius*cos(t)
    return m


def slip(h):
    yield 'ishi',block(-10,10,-1,-.3,-32,32)
    for i in range(160):
        yield 'board',block(-10,10,-.3,0,-32+i*.4,-31.6+i*.4)
    yield from galley()
    for j in range(17):
        z = 3.9*(j-8)
        for s in (-1,1):
            x = s*9.35
            yield 'ishi',block(x-.6,x+.6,0,1,z-.6,z+.6)
            yield 'post',block(x-.35,x+.35,1,h,z-.35,z+.35)
            yield 'brace',rod((x,h-4,z),(x*.55,h-.25,z),.21)
            if j<16:
                yield 'brace',rod((x,h-4,z),(x,h-.4,z+3.9),.16)
        yield 'tie',block(-9,9,h-.48,h,z-.25,z+.25)
        for k in range(-12,12):
            a,b = k*pi/24,(k+1)*pi/24
            yield 'arch',vault(a,b,9,.7,z-.35,.7,h)
            if k%3==0 and k!=-12:
                yield 'web',rod((7*sin(a),h,z),(9*sin(a),h+9*cos(a),z),.13)
    for k in range(-24,24):
        a,b = k*pi/48,(k+1)*pi/48
        yield 'purlin',vault(a,a+.025,9.7,.19,-32,64,h)
        for j in range(80):
            yield 'tile' if (j+3*k)%7 else 'clay',vault(a,b,9.89,.13,j*.8-32,.794,h)
        for z in (-32,31.55):
            yield 'gold' if k%4==0 else 'lagoon',vault(a,b,8.65,1.24,z,.45,h)
    for s in (-1,1):
        z = s*31.7
        for k in range(32):
            a,b = k*pi/16,(k+1)*pi/16
            yield 'gold',vault(a,b,2.7,.29,z-.15,.3,h+3.7)
            if k%2==0:
                yield 'spoke',rod((0,h+3.7,z),(2.7*sin(a),h+3.7+2.7*cos(a),z),.1)
        yield 'gold',rod((0,h+3.7,z-.3),(0,h+3.7,z+.3),.52)
        for u in (-1,1):
            yield 'brace',rod((u*2.95,h+3.7,z),(u*7,h+5.5,z),.16)


def members():
    for i in range(-2,3):
        for role,m in slip(20-5*abs(i)):
            yield role,m.apply_translation([20*i,0,-5*abs(i)])
