"""Exterior massing from the as-built ridge plan, not an interchangeable castle kit.

Plan coordinates are metres along the ridge, west to east; transverse coordinates
increase north. Dimensions are rounded studies of OSM building parts (see docs).
The canonical datum is the lower ward. The upper ward is 7.2 metres higher.
"""
import math
import numpy as np
import trimesh

from .alpine_site import bedrock
from . import castleworks
from .historic import oriented_profile, Voids, hull


def compose(c):
    sx,sy,sz=c.w/144,c.h/90,c.d/54
    base=12*sy
    X=lambda x:x*sx
    Z=lambda z:z*sz
    Y=lambda y:base+y*sy
    c.PALETTE.update(dress=(231,225,207,255),cornice=(210,206,191,255),gable=(235,231,216,255),
                     hall=(237,235,221,255) if c.variant=='weathered-stone' else (237,219,189,255),
                     tower=(226,224,207,255),roof=(66,72,76,255),spire=(61,72,76,255),light=(53,66,67,255),
                     gate=(185,87,55,255),terrace=(166,157,133,255))
    def shell(role,x0,x1,z0,z1,y0,y1):
        c.shell(role,X(x0),X(x1),Z(z0),Z(z1),Y(y0),Y(y1),.38,grade='concept')
    def part(role,x,z,w,d,lo,hi):
        c.box(role,X(x)/c.w,Z(z)/c.d,X(w)/c.w,Z(d)/c.d,Y(lo)/c.h,Y(hi)/c.h)
    def plane(face):
        c.roof_plane('roof',[(X(x),Y(y),Z(z)) for x,y,z in face],piece=2.4,course=.75)
    def face(axis,a,b,cross,lo,hi,bays,levels,role='hall',side=1,double=True):
        scale,trans=(sx,sz) if axis=='x' else (sz,sx)
        mid=(a+b)*scale/2; cross*=trans; v=Voids(Y(lo)); pitch=(hi-lo)/levels
        for j in range(levels):
            palas=(levels==5)
            paired=double and (j>=max(1,levels-2) or (palas and j==2))
            sill=Y(lo+(j+(.18 if palas else .26))*pitch)
            spring=sill+min((2.48 if palas else 1.85)*sy,pitch*sy*.47)
            bay_span=(b-a)*scale/bays
            radius=min((.55 if palas else .42)*scale,bay_span*.144) if paired else min(.66*scale,bay_span*.18)
            def detail(along,y,offset,w,h,d):
                pos=(along,y,cross+side*offset); dims=(w,h,d)
                c.add('dress',pos if axis=='x' else pos[::-1],dims if axis=='x' else dims[::-1])
            for k in range(bays):
                center=(a+(k+.5)*(b-a)/bays)*scale
                if axis=="x" and a==-69 and side==1 and j==3 and k==1:
                    v.arch(X(-61)-mid,X(1.22),Y(22.05),Y(24.55),.24,"palm_gate","dress")
                    continue
                if axis=="x" and a==-45 and side==1 and j==3 and k==1:
                    v.arch(center-mid,X(1.15),Y(22.05),Y(24.65),.24,"beize","dress")
                    continue
                if axis=='x' and a==-45 and side==1 and j==3 and k==5:
                    v.arch(center-mid,X(1.15),Y(22.05),Y(24.65),.24,'festspiel','dress')
                    continue
                if axis=="x" and a==-45 and side==1 and j in (3,4) and k==3:
                    floor = 22.05 if j==3 else 26.75
                    v.arch(center-mid,1.05*sx,Y(floor),Y(floor+2.45),.21,f"vice:{j}","dress")
                    continue
                if axis=="x" and a==-45 and side==-1 and j==3 and k==2:
                    v.arch(center-mid,1.1*sx,Y(22.05),Y(24.65),.22,"venus","dress")
                    continue
                if axis=='x' and a==-45 and side==-1 and j==3 and k==4:
                    v.arch(center-mid,1.12*sx,Y(22.05),Y(24.85),.24,'minstrels','dress')
                    continue
                offsets=(-radius-.19,radius+.19) if paired else (0.,)
                for offset in offsets:
                    at=center+offset
                    v.arch(at-mid,radius,sill,spring,.16,f'{j}-{k}-{offset:.2f}','dress')
                    castleworks.round_light(c, axis, at, cross-side*.15, sill, spring, radius,
                                            transom=.39 if j > 0 and (palas or paired) else None)
                    if palas or paired:
                        detail(at,sill-.11,.23,2*radius+.31,.22,.48)
                        for direction in (-1,1):
                            jamb=at+direction*(radius+.10)
                            for k0 in range(2):
                                detail(jamb,sill+(k0+.5)*(spring-sill)/2,.19,.19,(spring-sill)/2,.25)
                            detail(jamb,spring-.14,.23,.33,.20,.38)
        c.run(role,axis,mid,cross,(b-a)*scale,Y(lo),Y(hi),.44,v,grade='concept')
    def gable(axis,along,center,width,lo,peak):
        scale,trans=(sx,sz) if axis=='x' else (sz,sx)
        n=math.ceil((peak-lo)*sy/.72)
        for j in range(n):
            bottom=j/n; top=(j+1)/n; kmax=math.ceil(width*scale*(1-bottom)/1.45)
            for k in range(kmax):
                poly=[((center+width*(1-u)*(f-.5))*scale,Y(lo+(peak-lo)*u))
                      for f,u in ((k/kmax,bottom),((k+1)/kmax,bottom),((k+1)/kmax,top),(k/kmax,top))]
                if j==n-1:poly.pop()
                c.mesh('gable',oriented_profile(poly,.32,axis,0,along*trans))
    def roof(x0,x1,z0,z1,eave,peak):
        z=(z0+z1)/2
        for side in (z0-.20,z1+.20):plane([(x0-.22,eave,side),(x1+.22,eave,side),(x1+.22,peak,z),(x0-.22,peak,z)])
        for x in (x0,x1):gable('z',x,z,z1-z0,eave,peak)
    def range_(x0,x1,z0,z1,lo,top,ridge,bays,levels,endbays=3):
        for side,z in ((-1,z0),(1,z1)):face('x',x0,x1,z,lo,top,bays,levels,side=side)
        for side,x in ((-1,x0),(1,x1)):
            if x not in (-45,-12):
                face('z',z0,z1,x,lo,top,endbays,levels,side=side)
        for y in (lo+(top-lo)*.6,top-.45):shell('cornice',x0-.2,x1+.2,z0-.2,z1+.2,y,y+.4)
        roof(x0,x1,z0,z1,top,ridge)
    def tower(x,z,r,lo,shoulder,eave,tip):
        cx,cz=X(x),Z(z);r*=min(sx,sz)
        def ring(a,b,ra,rb,role):
            c.ring(role,cx,cz,r*ra,min(.36,r*ra*.28),Y(a),Y(b),top_radius=r*rb,grade='concept')
        ring(lo,shoulder,1,1,'tower');ring(shoulder,shoulder+1.6,1,1.23,'cornice')
        ring(shoulder+1.6,eave,1.21,1.21,'tower');ring(eave-.55,eave,1.30,1.30,'cornice')
        # A narrow, broken spire rises *behind* the embattled balcony. The
        # low lookout cap across the ward has an entirely different profile.
        tall=shoulder-lo>6
        if tall:
            ring(eave-.48,eave+.48,1.23,1.24,'tower')
            for k in range(18):
                arc=k*math.tau/18
                c.ring('tower',cx,cz,r*1.24,.32,Y(eave+.48),Y(eave+1.15),arc=(arc,arc+.16),grade='concept')
        profile=([(eave,.99),(eave+1.4,.91),(eave+.52*(tip-eave),.54),
                  (eave+.53*(tip-eave),.62),(tip-2.7,.075)] if tall else
                 [(eave,1.32),(eave+.64,1.24),(tip-1.15,.07)])
        for (y0,ra),(y1,rb) in zip(profile,profile[1:]):
            for k in range(16):
                a=k*math.tau/16;b=(k+1)*math.tau/16
                c.roof_plane('spire',[(cx+rr*r*math.cos(t),Y(y),cz+rr*r*math.sin(t)) for rr,y,t in
                                      ((ra,y0,a),(ra,y0,b),(rb,y1,b),(rb,y1,a))],course=.82,piece=1.35)
        # Slender offset tourelle interrupting the skyline of the northern stair.
        if tip>70:
            tx,tz=cx-r*.12,cz-r*.91
            c.ring('tower',tx,tz,.94*min(sx,sz),.27,Y(eave-1.2),Y(eave+4.35),grade='concept')
            for k in range(10):
                a=k*math.tau/10;b=(k+1)*math.tau/10
                c.roof_plane('spire',[(tx+rad*sx*math.cos(t),Y(yy),tz+rad*sz*math.sin(t)) for rad,yy,t in
                                      ((1.24,eave+4.35,a),(1.24,eave+4.35,b),(.028,eave+10.8,b),(.028,eave+10.8,a))],course=.65,piece=.9)
        # The galleries project on individual corbels; the stair windows spiral
        # up the shaft rather than reading as two dark slots in a blank drum.
        for j in range(18):
            a=j*math.tau/18; dx,dz=math.cos(a),math.sin(a)
            px,pz=cx+r*dx,cz+r*dz
            c.add('dress',(px+.26*dx,Y(shoulder+.15),pz+.26*dz),(.62,1.65*sy,.62))
            c.add('dress',(px+.12*dx,Y(shoulder+.84),pz+.12*dz),(.63,.44*sy,.63))
        for j in range(17):
            a=j*math.tau/8; y=lo+(shoulder-lo)*(.14+.78*j/17)
            if shoulder-lo>6:
                c.add('light',(cx+.99*r*math.cos(a),Y(y),cz+.99*r*math.sin(a)),(.30,1.16*sy,.21))
        pole=tip-(2.7 if tall else 1.15)
        c.drum('pinnacle',cx,cz,Y(pole)-.13,Y(tip),min(.34,.11*r),.025,sides=8)
        for q in (.16,.36,.56):
            cy=Y(pole+(tip-pole)*q); c.drum('dress',cx,cz,cy-.12,cy+.12,.22*(1-q),.15*(1-q),sides=8)
        # Dark recessed pairs under the crown alternate with pale masonry.
        # Their long axes follow the tangent, not global north or east.
        if tall:
            for j in range(12):
                a=j*math.tau/12
                for step in (-.065,.065):
                    t=a+step;px=cx+r*1.22*math.cos(t);pz=cz+r*1.22*math.sin(t)
                    c.add('light',(px,Y(eave-1.46),pz),(.18,1.38*sy,.18))
            for j in range(9):
                a=j*math.tau/9
                c.drum('dress',cx+r*1.22*math.cos(a),cz+r*1.22*math.sin(a),Y(eave+1.12),Y(eave+1.72),.22,.09,sides=8)
        for sign in (-1,1):
            for j in range(1,5):
                y=lo+(shoulder-lo)*j/5;part('light',x,z+sign*r/sz,.44,.15,y,y+1.4)
            for dx in (-.55,.55):
                part('light',x+dx,z+sign*r*1.18/sz,.48,.18,eave-2.7,eave-1.0)
    def dormer(x,z,y,sign):
        # Small upright slate lucarne, not another full-width transverse gable.
        shell('gable',x-.68,x+.68,z-.6,z+.6,y-.15,y+1.15)
        part('light',x,z+sign*.6,.55,.13,y+.10,y+.94)
        for side in (-1,1):plane([(x+.93*side,y+1.12,z-.8),(x+.93*side,y+1.12,z+.8),
                                (x,y+2.4,z+.8),(x,y+2.4,z-.8)])
    def chimney(x,z,foot,top):
        shell('cornice',x-.52,x+.52,z-.52,z+.52,foot,top)
        for y in (top-1.12,top-.38):
            shell('dress',x-.70,x+.70,z-.70,z+.70,y,y+.28)
        part('light',x,z-.52,.42,.11,top-1.,top-.46)
        for side in (-1,1):plane([(x-.75,top,z+side*.77),(x+.75,top,z+side*.77),
                                  (x+.75,top+.65,z),(x-.75,top+.65,z)])
    def niche(axis,at,cross,sill,spring,half,sign):
        scale,trans=(sx,sz) if axis=='x' else (sz,sx)
        depth=cross*trans+sign*.23
        castleworks.round_light(c, axis, at*scale, depth+sign*.03, Y(sill), Y(spring), half*scale)
        c.arch_head('dress',axis,at*scale,depth,.38,half*scale,Y(spring),.18)
        for side in (-1,1):
            for j in range(2):
                h=(spring-sill)/2
                pos=(at*scale+side*(half*scale+.09),Y(sill+(j+.5)*h),depth)
                c.add('dress',pos if axis=='x' else pos[::-1],(.19,h*sy,.21))
    def gable_trim(x,z0,z1,eave,tip,sign):
        mid=(z0+z1)/2
        for j in range(-2,3):
            niche('z',mid+j*1.6,x,eave+.42,eave+2.1+(2-abs(j))*.55,.37,sign)
        for j in (-1,1):
            chimney(x-sign*.35,z0+.55 if j<0 else z1-.55,eave-1.,eave+2.8)
        chimney(x-sign*.4,mid,tip-1.7,tip+.45)
    def skew(start):
        # Throne Hall follows the bend in the rock. Shear every member including
        # glazing and roof tiles, keeping the junction with the Singers' Hall fixed.
        for p in c.placements[start:]:
            old=np.asarray(p.position);dims=np.asarray(p.dimensions); q=p.parameters
            if 'vertices' in q: verts=np.asarray(q['vertices'])*dims+old
            else:
                box=trimesh.creation.box();verts=box.vertices*dims+old;q['faces']=box.faces.tolist();p.block_type='MESH'
            # LoD2: both the ridge and the end wall turn. A shear alone
            # leaves the west facade square to the much longer eastern wing.
            along=verts[:,0].copy()/sx; north=verts[:,2].copy()/sz
            taper=np.clip((-45-along)/24,0,1)
            verts[:,0]+=(.8-.165*(north-3))*taper*sx
            verts[:,2]+=(along+45)*.155*sz
            lo,hi=verts.min(0),verts.max(0); mid=(lo+hi)/2
            p.position=tuple(mid);p.dimensions=tuple(hi-lo);q['vertices']=((verts-mid)/(hi-lo)).tolist()
    # Rock extends the full length of the ensemble, rather than an oval pedestal.
    sections=[(-78,-6,3),(-72,-16,11),(-57,-19,18),(-34,-16,23),(-15,-21,24),
              (7,-25,27),(32,-24,23),(55,-24,24),(70,-23,21),(76,-14,12)]
    # Chipped strata rather than ten smooth, extruded trapezoids. Build one
    # manifold rock with an irregular rim and sloping feet below the facades.
    rng=np.random.default_rng(564); verts=[];faces=[]; n=80
    for i,x in enumerate(np.linspace(sections[0][0],sections[-1][0],n)):
        l,r=(np.interp(x,[q[0] for q in sections],[q[idx] for q in sections]) for idx in (1,2))
        # The local museum asset has a clipped underside. Above it, the
        # measured saddle runs from the western ledge to the lower gate.
        # 21 transverse samples preserve the falling ground beneath the Bower.
        for j in range(21):
            z=l-4+(r-l+8)*j/20;h=max(.17,base+float(bedrock(x,z))*sy)
            if x>=33 and abs(z)<12:  # cut the saddle to the carriage road subgrade
                h=min(h,Y(-.16))
            verts.append((X(x),h,Z(z)))
    # Match the bottom tessellation to the top grid. Cap perimeter edges with
    # indexed quads, including along a flat cliff edge where a fan degenerates.
    top=len(verts); verts += [(x,0,z) for x,_,z in verts]
    def quad(a,b,c0,d):faces.extend(((a,b,c0),(a,c0,d)))
    for i in range(n-1):
        for j in range(20):
            a=i*21+j;b=a+21;quad(a,b,b+1,a+1);quad(top+a+1,top+b+1,top+b,top+a)
    rim=list(range(21))+[i*21+20 for i in range(1,n)]+list(range((n-1)*21+19,(n-1)*21-1,-1))+[i*21 for i in range(n-2,0,-1)]
    for a,b in zip(rim,rim[1:]+rim[:1]):quad(a,b,b+top,a+top)
    rock=trimesh.Trimesh(vertices=verts,faces=faces);rock.fix_normals();c.mesh('crag',rock)
    # Stone paving and the retaining face separate the two court levels.
    for x0,x1,z0,z1,y in ((-13,33,-18,13,7.2),(33,68,-19,17,.1)):
        c.slab('terrace',X(x0),X(x1),Z(z0),Z(z1),Y(y)-.24,Y(y),module=2.2)
    shell('curtain',-13,33,-18,13,-7,7.2)
    for j in range(32):
        x=33+(j+.5)*.30; h=7.2*(32-j)/32
        c.slab('stair',X(x-.15),X(x+.15),Z(-17.5),Z(-13),Y(h)-.24,Y(h),module=1.4)
    start=len(c.placements)
    range_(-69,-45,-8.5,14.5,0,33,47.3,4,5,4)
    # The western two-tier loggia faces the lake and projects from the gable end.
    for y in (16,21.1):
        c.slab('dress',X(-71),X(-68.7),Z(-5),Z(11),Y(y)-.32,Y(y),module=1.5)
        for j in range(8): part('dress',-70.7,-4.6+j*2.15,.52,.52,y,y+4.3)
        for j in range(7): c.arch_head('dress','z',Z(-3.525+j*2.15),X(-70.7),.42,.83*sz,Y(y+3),.16)
    if c.line('roofline')=='dormered-ridge':
        for x in (-64,-57,-50):
            for z,sgn in ((-6,-1),(12,1)):dormer(x,z,36.3,sgn)
    gable_trim(-69,-8.5,14.5,33,47.3,-1)
    # Weathered stone caps terminate both corners of the west gable, while
    # the open loggia is capped by a shallow hipped roof of its own.
    for z in (-8.4,14.4):
        c.ring('dress',X(-69),Z(z),.77*min(sx,sz),.22,Y(32.8),Y(36.6),grade='concept')
        for k in range(8):
            aa=k*math.tau/8;bb=(k+1)*math.tau/8
            c.roof_plane('spire',[(X(-69+r*math.cos(t)),Y(y),Z(z+r*math.sin(t))) for r,y,t in
                                 ((.86,36.6,aa),(.86,36.6,bb),(.04,40.2,bb),(.04,40.2,aa))],course=.55,piece=.8)
    plane([(-71.42,26,-5.6),(-71.42,26,11.6),(-69.0,27.6,10.4),(-69.0,27.6,-4.4)])
    for y in (15.85,21.,25.55):
        for j in range(13):part('dress',-70.45,-4.9+1.30*j,1.12,.36,y-1.0,y)
    for y in (10.2,20.85,31.7,32.5):shell('cornice',-69.25,-44.8,-8.76,14.76,y,y+.25)
    for x in (-63,-55):chimney(x,7,39,44.3)
    from .throne import throne_hall
    throne_hall(c,X,Y,Z)
    skew(start)
    from .palmenhof import garden as palms
    palms(c,X,Y,Z)
    from .sternwarte import observatory
    observatory(c,X,Y,Z)
    range_(-45,-12,-5.4,11.6,0,33.8,46.2,7,5)
    from .palas import singers_hall
    singers_hall(c,X,Y,Z)
    from .festspiel import palace
    palace(c,X,Y,Z)
    from .beize import falconry
    falconry(c,X,Y,Z)
    from .grotto import winter_garden
    winter_garden(c,X,Y,Z)
    from .hesperides import citrus
    citrus(c,X,Y,Z)
    from .lohengrin import theatre
    theatre(c,X,Y,Z)
    from .kundry import workshops
    workshops(c,X,Y,Z)
    from .melusine import garden
    garden(c,X,Y,Z)
    from .echo import music
    music(c,X,Y,Z)
    from .undine import baths
    baths(c,X,Y,Z)
    from .bergkristall import crystal
    crystal(c,X,Y,Z)
    from .minnesang import court
    court(c,X,Y,Z)
    from .belvedere import stair_tower
    stair_tower(c,X,Y,Z)
    if c.line('roofline')=='dormered-ridge':
        for x in (-40,-33,-26,-19):
            for z,sgn in ((-3,-1),(9.2,1)):dormer(x,z,35.4,sgn)
    gable_trim(-12,-5.4,11.6,33.8,46.2,1)
    for y in (10.2,20.85,32.4,33.25):shell('cornice',-45,-11.84,-5.68,11.86,y,y+.25)
    # The eastern half of the Palas steps towards the ravine. Its tall
    # projecting balcony, with paired arches, casts a shadow several metres
    # deep. It does not read as another row of pasted-on windows.
    face('x',-28.1,-16.0,-8.55,.3,22.0,3,4,side=-1)
    for x,sign in ((-28.1,-1),(-16.,1)):
        face('z',-8.55,-5.2,x,.3,22.,1,4,side=sign)
    c.slab('terrace',X(-28.4),X(-15.8),Z(-8.9),Z(-5.15),Y(21.7),Y(22.05),module=1.8)
    for x in (-27.8,-25.3,-22.5):
        part('dress',x,-8.65,.47,.51,22,26.2)
    for x in (-26.55,-23.9):c.arch_head('dress','x',X(x),Z(-8.65),.55,1.02*sx,Y(25.05),.24)
    plane([(-28.45,26.4,-9),(-22.2,26.4,-9),(-23.3,27.9,-5.2),(-27.5,27.9,-5.2)])
    for x in (-38,-22):chimney(x,6.8,38.4,43.8)
    tower(-49.8,14.8,3.75,0,54.3,61,78);tower(-43,-7.1,2.9,0,40.2,46.6,59)
    # Wall dormers interrupt the eave line, unlike roof-only lucarnes. Their
    # square stone bases and pointed weatherings are clear in the southwest view.
    for x in (-59,-27,-13.3):
        face_z=(-10.5 if x<-45 else -4.6); y=34 if x<-45 else 33
        shell('gable',x-.88,x+.88,face_z-.38,face_z+1.1,y-.8,y+2.65)
        part('light',x,face_z-.38,.54,.16,y+.25,y+1.8)
        for j in range(4):
            corners=[(-1.,-.95),(1.,-.95),(1.,.95),(-1.,.95)]
            a,b=corners[j],corners[(j+1)%4]
            plane([(x+a[0],y+2.65,face_z+.30+a[1]),(x+b[0],y+2.65,face_z+.30+b[1]),(x,y+6.3,face_z+.30)])
    # Upper ward: the two ranges do not fill the court, nor is there a central keep.
    def hipped_range(x0,x1,n0,n1,lo,eave,ridge,bays,levels):
        for side,n0a in ((-1,n0),(1,n1)):face('x',x0,x1,n0a,lo,eave,bays,levels,side=side)
        for side,x in ((-1,x0),(1,x1)):face('z',n0,n1,x,lo,eave,2,levels,side=side)
        mid=(n0+n1)*.5; inset=min((n1-n0)*.34,(x1-x0)*.4)
        l=(x0+inset,ridge,mid);r=(x1-inset,ridge,mid)
        for n0a in (n0-.22,n1+.22):plane([(x0-.22,eave,n0a),(x1+.22,eave,n0a),r,l])
        for x,pt in ((x0-.22,l),(x1+.22,r)):plane([(x,eave,n0-.22),(x,eave,n1+.22),pt])
        for y in (lo+(eave-lo)*.37,lo+(eave-lo)*.67,eave-.4):shell('cornice',x0-.2,x1+.2,n0-.2,n1+.2,y,y+.27)
    hipped_range(-10.8,11.6,-18.7,-8.6,1.4,20.2,24.1,5,3)  # Kemenate
    shell('curtain',-10,14,-18.5,-9,-11,1.4)
    shell('curtain',-1.3,4,-20.8,-17.4,-11,1.4)
    # Battered dwarf buttresses carry the south wall into the measured rock.
    for x in (-9.45,-4.35,2.0,7.2,13.3):
        for j in range(16):
            y=-11+j*.774;dep=.43+.95*(1-j/16)
            part('curtain',x,-18.47-dep/2,1.04,dep,y,y+.774)
    # Bower's projecting south bay and covered balcony above the ravine.
    hipped_range(-2.8,3.1,-21.35,-16.2,1.4,20.1,24.1,2,3)
    # Raised western pavilion with a pyramidal roof, standing proud of the
    # Bower's long hip (LoD2 apex -10.6,-15.2,27.0). Its buttressed base
    # descends below the court; the upper rooms have small paired lights.
    hipped_range(-13.6,-7.6,-18.55,-11.8,1.0,23.75,27.,2,3)
    shell('curtain',-13.6,-7.6,-18.55,-11.8,-11.6,1.0)
    c.slab('dress',X(4),X(12),Z(-20.3),Z(-18.2),Y(11.2)-.4,Y(11.2),module=1.5)
    for j in range(5):part('dress',4.5+j*1.7,-20,.35,.35,11.1,14.9)
    plane([(4,14.85,-20.4),(12,14.85,-20.4),(12,16.1,-18.1),(4,16.1,-18.1)])
    hipped_range(-4.1,14.0,9.5,23.1,0,20.6,27.0,4,4)       # Ritterhaus
    range_(-12,33,10.5,14,6,17,19,9,2,1)
    range_(40,60,13.6,16.8,0,12,14,5,2,1)
    # Viereckturm: rectangular shaft, flared parapet, smaller drum and LOW crown.
    shell('tower',32.5,41.5,8.7,18.1,0,31.5)
    for j in range(4):
        e=.23*j;shell('cornice',32.45-e,41.55+e,8.65-e,18.15+e,31.4+j*.50,31.9+j*.50)
    shell('tower',31.7,42.3,7.9,18.9,33.4,34.6)
    c.slab('dress',X(31.7),X(42.3),Z(7.9),Z(18.9),Y(34.4)-.32,Y(34.4),module=1.35)
    # Deep machicolation brackets at the lookout: narrow at their feet,
    # spreading out to the projecting table. Ribbons alone lose this in silhouette.
    for axis in ('x','z'):
        for sign in (-1,1):
            for j in range(4):
                for lift in range(5):
                    u=lift/5;v=(lift+1)/5
                    along=(33.65+2.15*j) if axis=='x' else (10.0+2.22*j)
                    cross=(13.4+sign*4.68) if axis=='x' else (37+sign*4.5)
                    pts=[]
                    for f in (u,v):
                        for edge in (-1,1):
                            for deep in (-.04,.08+.84*f):
                                a=along+edge*(.16+.43*f); b=cross+sign*deep
                                xx,zz=(a,b) if axis=='x' else (b,a)
                                pts.append((X(xx),Y(28.7+3.1*f),Z(zz)))
                    c.mesh('dress',hull(pts))
    for sign in (-1,1):
        for j in range(5):
            xx=33.5+j*1.8;zz=9.7+j*1.8
            part('dress',xx,13.4+sign*4.66,.48,.75,29.4,31.9)
            part('dress',37+sign*4.55,zz,.75,.48,29.4,31.9)
        for j in range(4):part('light',37,13.4+sign*4.69,.66,.18,5+j*6,6.5+j*6)
    tower(37,13.4,3.55,34.4,39.6,45.4,50.8)
    # Roofed round stair bay at the east end of the Bower.
    tx,tz=X(12.8),Z(19.5);rr=2.43*min(sx,sz)
    c.ring('tower',tx,tz,rr,.33,Y(2.0),Y(31.2),grade='concept')
    for k in range(10):
        a=k*math.tau/10;b=(k+1)*math.tau/10
        c.roof_plane('spire',[(tx+s*rr*math.cos(t),Y(h),tz+s*rr*math.sin(t)) for s,h,t in
                             ((1.10,31.2,a),(1.10,31.2,b),(.04,33.6,b),(.04,33.6,a))],course=.65,piece=1.2)
    # Eastern gate is transverse to the spine. Both side turrets are OPEN, crenellated.
    for z0,z1 in ((-18.9,-8.5),(8.5,16.6)):
        face('z',z0,z1,66,0,11.5,4,2,'gate');face('z',z0,z1,59,0,11.5,4,2,side=-1)
        for z in (z0,z1):face('x',59,66,z,0,11.5,2,2,'gate',side=-1 if z==z0 else 1)
        plane([(59,12.8,z0),(66,11.7,z0),(66,11.7,z1),(59,12.8,z1)])
    from .carriage import gate
    gate(c,X,Y,Z)
    from .coachcourt import court
    court(c,X,Y,Z)
    for x in (60.4,66):
        face('z',-5,5,x,6.35,17,3,2,'gate',side=1 if x==66 else -1)
    for z in (-5,5):face('x',60.4,66,z,6.35,17,2,2,'gate')
    for z in (-5,5):plane([(60.2,17,z),(66.4,17,z),(66.4,21.4,0),(60.2,21.4,0)])
    for x in (60.4,66):gable('z',x,0,10,17,21.4)
    for z in (-19.15,16.75):
        rr=2.05*min(sx,sz); cx=X(66);cz=Z(z)
        c.ring('tower',cx,cz,rr,.36,Y(0),Y(17.8),grade='concept')
        c.ring('cornice',cx,cz,rr*1.13,.48,Y(17.8),Y(18.7),grade='concept')
        for j in range(10):
            a=j*math.tau/10;c.ring('tower',cx,cz,rr*1.13,.38,Y(18.7),Y(19.6),arc=(a,a+.32),grade='concept')
    # Positive glTF Z faces south. Reflect the documented north-positive plan once.
    for p in c.placements:
        x,y,z=p.position;p.position=(x,y,-z)
        if p.block_type=='MESH':
            p.parameters['vertices']=[[a,b,-d] for a,b,d in p.parameters['vertices']]
            p.parameters['faces']=[f[::-1] for f in p.parameters['faces']]
    return c.document(dict(study=c.form.name,summit=base,upper_ward_rise=7.2*sy,plan_source='OSM contributors; see docs/NEUSCHWANSTEIN.md'))
