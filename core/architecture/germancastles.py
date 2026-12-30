"""Exterior castle studies: a Bavarian palace, a Moselle Ganerbenburg and a Swabian hill seat."""
import math
import sys

import trimesh

from . import castleworks
from .historic import hull, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('germancastles', '1.1.0', 'German Castle Architect')
STYLE = 'german-castles'
BAVARIA, EIFEL, SWABIA = ('neuschwanstein-inspired-palace', 'burg-eltz-inspired-castle',
                          'hohenzollern-inspired-castle')
KINDS = dict(verdigris='roof', myrtle='ornament', citrus='ornament', lake='ornament', press_iron='ornament',cannon="ornament",stream='ornament', pane='window', tuf='wall', leaf='ornament', gold='wall', lapis='wall', serpent='wall', basalt='floor', firebrick='wall', limestone='wall', rib='wall', web='wall', pavement='floor', casement='beam', crag='foundation', terrace='foundation', hall='wall', roof='roof', tower='wall',
             spire='roof', cornice='beam', light='window', sill='beam', gable='wall',
             dress='ornament', tracery='ornament', stair='floor', framing='beam', gate='wall', curtain='wall', pinnacle='ornament')
SUBSTANCES = dict(verdigris='copper', press_iron='wrought-iron',cannon="bell-bronze",pane='window-glass', tuf='granite', casement='oak', crag='granite', roof='slate', spire='slate', framing='oak', light='window-glass',
                  gate='sandstone', pinnacle='bell-bronze', terrace='earth-fill')
MASSIVE = {'crag': 'In-situ bedrock of the castle hill, not a quarried building member.'}
DATA = {
    BAVARIA: ('Long pale palas, red gatehouse and a high watchtower on an Alpine ledge.', (144, 90, 54)),
    EIFEL: ('Cluster of steep-roofed family houses, jettied gables and oriel turrets on a rock spur.', (44, 45, 36)),
    SWABIA: ('Crowned hilltop enclosure with polygonal curtain, chapel and needle towers.', (68, 48, 50)),
}
FORMS = {name: form(name, desc, dims, ('weathered-stone', 'warm-ivory'),
                    ('crag', 'terrace', 'hall', 'tower', 'roof', 'spire', 'light'),
                    size={k: (round(v*.82), round(v*1.2)) for k, v in zip(('width','height','depth'), dims)},
                    lines={'roofline': ('plain-ridge', 'dormered-ridge')}) for name, (desc, dims) in DATA.items()}
random_controls = controls_for(sys.modules[__name__])


class Castle(Poem):
    module = sys.modules[__name__]
    SIZE = (25., 175.)

    # Site plans use fractions of the requested envelope; y is the elevation above the foot of the rock.
    def solid(self, role, points):
        self.mesh(role, hull([(x*self.w, y*self.h, z*self.d) for x, y, z in points]))

    def box(self, role, x, z, width, depth, lo, hi):
        x,z,w,d=x*self.w,z*self.d,width*self.w,depth*self.d
        a,b=lo*self.h,hi*self.h
        if role == 'light':
            if w < d:
                w = min(w, .20)
            else:
                d = min(d, .20)
        if role in ('gate','hall','gable','cornice','framing') and min(w,d)>1.0:
            self.shell(role,x-w/2,x+w/2,z-d/2,z+d/2,a,b,min(.35,w/4,d/4),grade='concept')
        else:
            # The glazing is assembled from panes rather than one storey-high sheet.
            rows=max(1,math.ceil((b-a)/(3 if role=='light' else 2.4)))
            for i in range(rows):
                self.add(role,(x,a+(b-a)*(i+.5)/rows,z),(w,(b-a)/rows,d))

    def roof(self, x,z,w,d,eave,peak,hip):
        ends=[(x+i*w/2,eave,z+j*d/2) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
        left,right=(x-hip*w,peak,z),(x+hip*w,peak,z)
        for face in ((ends[0],ends[1],right,left),(ends[1],ends[2],right),
                     (ends[2],ends[3],left,right),(ends[3],ends[0],left)):
            self.roof_plane('roof',[(a*self.w,b*self.h,c*self.d) for a,b,c in face],course=.64,piece=2.0)

    def hill(self, level):
        # A longitudinal rock spur. The offsets are correlated around the contour;
        # breaks in individual strata give the cliff talus rather than a turned plinth.
        n=39
        rings=[]
        for j,(y,rx,rz) in enumerate(((0,.60,.64),(.25,.57,.61),(.57,.53,.53),(.78,.49,.49),(1,.46,.45))):
            ring=[]
            for i in range(n):
                a=math.tau*i/n
                r=1+.075*math.sin(3*a+1)+.053*math.sin(7*a)+.04*math.cos(12*a)
                r*=self.vary(f'joint-{j}-{i}',.053)
                h=y if j in (0,4) else y*self.vary(f'stratum-{j}-{i}',.26)
                ring.append((rx*r*math.cos(a)*self.w,level*h*self.h,rz*r*math.sin(a)*self.d))
            rings.append(ring)
        verts=sum(rings,[]); faces=[]
        for j in range(len(rings)-1):
            for i in range(n):
                a=j*n+i; b=j*n+(i+1)%n
                faces.extend(((a,a+n,b),(b,a+n,b+n)))
        for i in range(1,n-1): faces.extend(((0,i,i+1),(4*n,4*n+i+1,4*n+i)))
        mesh=trimesh.Trimesh(vertices=verts,faces=faces);mesh.fix_normals();self.mesh('crag',mesh)
        self.solid('terrace',[(x/self.w*.98,h,z/self.d*.98) for x,_,z in rings[-1] for h in (level,level+.006)])
        return level+.006

    def arch(self,x,z,spring,radius,ring,side=1):
        # Individual voussoirs follow the semicircle; the centre stays open.
        for i in range(9):
            pts=[(rr*math.cos(math.pi*t/9),spring+rr*math.sin(math.pi*t/9))
                 for rr,t in ((radius,i),(radius+ring,i),(radius+ring,i+1),(radius,i+1))]
            self.mesh('dress',oriented_profile(pts,.22,'x',x,z+side*.09))

    def beam(self,x0,y0,x1,y1,z):
        self.solid('framing',[(x+dx,y,z+dz) for x,y in ((x0,y0),(x1,y1))
                              for dx in (-.0018,.0018) for dz in (-.0025,.0025)])

    def front_gable(self,x,z,w,d,lo,peak,timber=False):
        # Transverse gable with its ridge running into the main roof.
        front=z-d/2; rear=z+d/2
        for end in (front,rear):
            rows=math.ceil((peak-lo)*self.h/.72)
            for j in range(rows):
                u=j/rows; v=(j+1)/rows
                width=w*(1-u); blocks=max(1,math.ceil(width*self.w/1.4))
                for k in range(blocks):
                    self.solid('gable',[(x+w*(f-.5)*(1-t),lo+(peak-lo)*t,end+dz)
                               for t in (u,v) for f in (k/blocks,(k+1)/blocks) for dz in (-.002,.002)])
        for side in (-1,1):
            points=[(x+side*(w*.51 if y==lo else 0),y,zz) for y,zz in
                    ((lo,front-.009),(lo,rear+.009),(peak,rear+.009),(peak,front-.009))]
            self.roof_plane('roof',[(a*self.w,b*self.h,c*self.d) for a,b,c in points],course=.58,piece=1.25)
        for i in range(3):
            y=lo+(peak-lo)*i/4; width=w*(1-i/4)
            if timber:
                self.add('framing',(x*self.w,y*self.h,(front-.004)*self.d),(width*self.w,.15,.18))
                for sign in (-1,1):
                    self.beam(x+sign*width*.42,y,x+sign*width*.14,y+(peak-lo)*.22,front-.006)
            self.box('light',x,front-.002,.012,.004,y+.007,y+.025)

    def turret(self, x, z, radius, lo, eave, tip):
        r = radius*self.w
        def drum(role, a, b, r0, r1):
            cx,cz=x*self.w,z*self.d
            y0,y1=a*self.h,b*self.h
            if role in ('tower','cornice'):
                self.ring(role,cx,cz,r*r0,min(.32,r*r0*.35),y0,y1,top_radius=r*r1,grade='concept')
            elif role=='spire':
                for i in range(12):
                    face=[(cx+rr*r*math.cos(j*math.tau/12),y,cz+rr*r*math.sin(j*math.tau/12))
                          for rr,y,j in ((r0,y0,i),(r0,y0,i+1),(r1,y1,i+1),(r1,y1,i))]
                    self.roof_plane(role,face,thickness=.035,course=1.0,piece=1.25)
            else:
                self.drum(role,cx,cz,y0,y1,r*r0,r*r1,sides=12)
        drum('tower', lo, eave-.12*(eave-lo), .80, .80)
        drum('cornice',eave-.12*(eave-lo),eave-.088*(eave-lo),.80,1)
        drum('tower',eave-.088*(eave-lo),eave,1,1)
        drum('cornice', eave-.022, eave, 1.09, 1.09)
        drum('spire', eave, eave+.023, 1.31, .98)
        drum('spire', eave+.023, tip-.022, .98, .05)
        drum('pinnacle', tip-.022, tip, .075, .016)
        for dx,dz in ((0,-1),(-1,0),(1,0),(0,1)):
            self.box('light', x+dx*radius*.78, z+dz*r/self.d*.78,
                     radius*(.35 if dz else .24), r/self.d*(.35 if dx else .24), eave-.10, eave-.045)

    def house(self, x,z,w,d,lo,eave,peak, bays, floors, *, timber=False, role='hall'):
        self.box(role,x,z,w,d,lo,eave)
        self.box('cornice',x,z,w+.012,d+.014,eave-.016,eave)
        # A hipped roof with a long horizontal ridge, not a cone on a box.
        if peak > eave:
            self.roof(x,z,w+.024,d+.028,eave,peak,.37)
        for floor in range(floors):
            pitch=(eave-lo)/floors
            y=lo+(floor+.29)*pitch
            if floor in (1,floors-1) and not timber and floors>2:
                self.box('cornice',x,z,w+.009,d+.014,lo+floor*pitch-.007,lo+floor*pitch)
            if timber and floor:
                self.box('framing',x,z,w+.007,d+.009,lo+floor*pitch,lo+floor*pitch+.011)
            for side in (-1,1):
                face=z+side*(d/2)
                for bay in range(bays):
                    xx=x+w*((bay+.5)/bays-.5)
                    self.box('light',xx,face,w/bays*.31,.006,y,y+pitch*.47)
                    self.box('sill',xx,face,w/bays*.43,.012,y-.007,y)
                    if floor==floors-1 and not timber and pitch*self.h>1.8 and role!='gate':
                        rr=w/bays*.155*self.w
                        self.arch(xx*self.w,face*self.d,(y+pitch*.47)*self.h,rr,.12,side)
                        self.box('tracery',xx,face+side*.001,.0028,.005,y,y+pitch*.47)
                    if timber:
                        self.beam(xx-w/bays*.39,y-.20*pitch,xx-w/bays*.18,y+.55*pitch,face+side*.004)
                        self.beam(xx+w/bays*.39,y-.20*pitch,xx+w/bays*.18,y+.55*pitch,face+side*.004)
                        self.box('framing',xx-w/bays*.42,face,.008,.008,y-.29*pitch,y+.71*pitch)
                for k in range(max(2,bays//2)):
                    zz=z+d*((k+.5)/max(2,bays//2)-.5)
                    self.box('light',x+side*(w/2),zz,.006,.022,y,y+pitch*.47)
        if peak > eave and bays >= 4 and self.line('roofline')=='dormered-ridge':
            for i in range(1,bays,2):
                xx=x+w*(i/bays-.5)*.84
                f=z-d*.39
                self.box('gable',xx,f,.027,.043,eave+.012,eave+(peak-eave)*.36)
                self.box('light',xx,f-.021,.012,.004,eave+(peak-eave)*.19,eave+(peak-eave)*.31)
                y=eave+(peak-eave)*.36
                self.roof(xx,f,.038,.058,y,y+.027,.38)

    def wall(self, a,b, base, top):
        dx,dz=b[0]-a[0],b[1]-a[1]
        n=math.hypot(dx,dz)
        def segment(role, t0,t1,lo,hi):
            self.solid(role, [(a[0]+dx*t-s*dz/n*.009,y,a[1]+dz*t+s*dx/n*.009)
                              for t in (t0,t1) for s in (-1,1) for y in (lo,hi)])
        rows=math.ceil((top-base)*self.h/.78)
        columns=math.ceil(math.hypot(dx*self.w,dz*self.d)/1.35)
        for j in range(rows):
            cuts=[0]+[(i+.5*(j%2))/columns for i in range(columns) if 0<i+.5*(j%2)<columns]+[1]
            for a0,a1 in zip(cuts,cuts[1:]):
                segment('curtain',a0,a1,base+(top-base)*j/rows,base+(top-base)*(j+1)/rows)
        count=max(2,round(n*self.w/1.8))
        for i in range(count):
            segment('curtain',i/count,(i+.54)/count,top,top+.017)

    def approach(self,x,z0,z1,base):
        # Three barrel arches descending from the gate. Each arch has a clear
        # intrados and carries a level landing; shallow steps join the landings.
        width=2.35; axis=x*self.w; run=(z0-z1)*self.d/3
        cursor=z0*self.d
        for bay in range(3):
            middle=cursor-run/2
            height=base*self.h*(1-.27*bay); r=run*.37
            r=min(r,1.35,height*.57); spring=height-r-.30
            for side in (-1,1):
                cross=axis+side*(width/2-.22)
                self.arch_head('dress','z',middle,cross,.44,r,spring,.23)
                for sign in (-1,1):
                    a,b=sorted((middle+sign*r,middle+sign*run/2))
                    self.ashlar('dress',(cross,spring/2,(a+b)/2),(.44,spring,b-a),axis='z',grade='concept')
                    if run/2>r+.23:
                        a,b=sorted((middle+sign*(r+.23),middle+sign*run/2))
                        self.ashlar('dress',(cross,(height+spring)/2,(a+b)/2),(.44,height-spring,b-a),axis='z',grade='concept')
                for k in range(5):
                    zz=middle+(k-2)*run/5
                    self.add('dress',(cross,height+.34,zz),(.29,.68,run/5))
            for k in range(6):
                zz=middle+(k-2.5)*run/6
                self.add('stair',(axis,height-.07,zz),(width,.14,run/6))
            # Stepped stone noses bridge each change of grade on the approach.
            drop=base*self.h*(.27 if bay<2 else .46); count=math.ceil(drop/.21)
            for k in range(count):
                zz=middle-run/2-(k+.5)*.27
                self.add('stair',(axis,height-(k+.5)*drop/count,zz),(width,drop/count,.27))
            cursor=middle-run/2-count*.27

    def gate_lodge(self,x,z,w,d,base,ceiling,eave,peak):
        gap=2.45/self.w
        pier=(w-gap)/2
        for sign in (-1,1):
            self.box('gate',x+sign*(gap+pier)/2,z,pier,d,base,ceiling)
        self.house(x,z,w,d,ceiling,eave,peak,3,1,role='gate')
        for sign in (-1,1):
            self.arch(x*self.w,(z+sign*d/2)*self.d,ceiling*self.h-1.225,1.225,.30,sign)

    def compose(self):
        name=self.form.name
        stone={BAVARIA:(231,222,199), EIFEL:(165,145,126), SWABIA:(194,158,112)}[name]
        if self.variant=='warm-ivory': stone=(234,207,168)
        self.PALETTE={k:(*v,255) for k,v in dict(press_iron=(49,58,62),cannon=(68,87,76),casement=(157,119,80),hall=stone,tower=stone,curtain=stone,roof=(56,72,82),
            spire=(45,64,76),crag=(116,113,102),terrace=(119,134,94),cornice=(213,192,158),
            gate=(176,94,68),light=(47,58,63),sill=(214,197,165),framing=(127,48,33),
            gable=(234,218,183),pinnacle=(201,157,73),dress=(219,198,163),tracery=(171,154,125),stair=(176,168,149)).items()}
        if name==BAVARIA:
            from .neuschwanstein import compose
            return compose(self)
        if name==EIFEL:
            from .burgeltz import compose
            return compose(self)
        from .hohenzollern import compose
        return compose(self)


def build_document(request):
    return Castle(request).compose()


def rule_checks(document, _form):
    if _form.name == SWABIA:
        from .vorwerk import keyed
        from .salient import intact
        from . import arsenal
        from . import royal_library
        from . import falkenstein
        from . import adler
        from . import panzerhof
        from . import reitschule
        from . import donner
        from . import schildrad
        from . import lazarett
        from . import hirsch
        from . import falkenhof
        from . import rossburg
        from . import brunnen
        from . import schiene
        from . import reitfels
        from . import gusswerk
        from . import zugturm
        from . import greifenring
        yield ("greifenring", greifenring.intact(document.placements), "Flight court complete.",
               "Lost stair flag, shelf, roof tile or arch key.", [])
        yield ("zugturm", zugturm.intact(document.placements), "Cliff batteries complete.",
               "Lost road key, magazine, gun or lift component.", [])
        yield ("gusswerk", gusswerk.intact(document.placements), "Foundry complete.",
               "Lost rail, bell carriage, mould or casting arch.", [])
        yield ("reitfels", reitfels.intact(document.placements), "Riding school complete.",
               "Lost ramp stone, stable grille, basin or arch key.", [])
        yield ("schiene", schiene.intact(document.placements), "Incline complete.",
               "Lost rail, car, magazine key, gun or trophy.", [])
        yield ("brunnen", brunnen.intact(document.placements), "Draw well complete.",
               "Lost bridge key, leat, stair, wheel or bucket member.", [])
        yield ("rossburg", rossburg.intact(document.placements), "Cavalry palace complete.",
               "Lost ramp flag, casemate key, tracery or tribune member.", [])
        yield ("falkenhof", falkenhof.intact(document.placements), "Falcon court complete.",
               "Missing mews arch, stair, nest component or court boss.", [])
        yield ("hirsch", hirsch.intact(document.placements), "Hunt lodge complete.",
               "Lost hunt arch, drawspan, rack, corbel nose or kennel step.", [])
        yield ("lazarett", lazarett.intact(document.placements), "Recovery wards complete.",
               "Lost ward arch, bridge key, ramp or bed.", [])
        yield ("schildrad", schildrad.intact(document.placements), "Harness hall complete.",
               "Lost proof arch, range stair, target or carousel component.", [])
        yield ("donner", donner.intact(document.placements), "Gun decks complete.",
               "Lost casemate key, lift flight, stair or gun component.", [])
        yield ("reitschule", reitschule.intact(document.placements), "Riding school complete.",
               "Lost vault key, ramp flag, manger, bench or stair.", [])
        yield ("panzerhof", panzerhof.intact(document.placements), "Armoury complete.",
               "Lost gun-store key, road flag, stair, gallery key or trophy.", [])
        yield ("adler", adler.intact(document.placements), "Dynastic chapel complete.",
               "Lost burial ring, tomb lid, stair, tribune key or sanctuary panel.", [])
        yield ("falkenstein", falkenstein.intact(document.placements), "Radial battery complete.",
               "Missing casemate key, cannon or haulage flag.", [])
        yield ("royal_library", royal_library.intact(document.placements), "Library complete.",
               "Lost vault, arch key, reading bay or spiral tread.", [])
        yield ("arsenal", arsenal.intact(document.placements), "Gun road and magazines complete.",
               "Missing arsenal key or gun ramp flag.", [])
        yield ("east_battery", intact(document.placements), "Battery and descent complete.",
               "Missing casemate key or ramp course.", [])
        yield ('bridgehead', keyed(document.placements), 'Bridge and casemates keyed.',
               'Missing span or traverse key.', [])
    if _form.name == BAVARIA:
        from .palas import intact
        from . import throne
        from . import grotto
        yield ('venus', grotto.intact(document.placements), 'Garden arcades and cascade complete.',
               'Lost reservoir, arcade key, glass vault or waterfall course.', [])
        from . import carriage
        from . import coachcourt
        from . import lohengrin
        from . import kundry
        from . import melusine
        from . import echo
        from . import undine
        from . import bergkristall
        from . import beize
        yield ("beize", beize.intact(document.placements), "Flying court complete.",
               "Lost falconry arch key, stair, grille, lure or perch.", [])
        from . import logen
        yield ("logen", logen.intact(document.placements), "Royal boxes complete.",
               "Lost stair, box seat, arcade key or barrel stone.", [])
        from . import festspiel
        yield ('festspiel', festspiel.intact(document.placements), 'North stage and auditorium complete.',
               'Lost stage rigging, seat, stair, arch key or barrel stone.', [])
        from . import sternwarte
        yield ("sternwarte", sternwarte.intact(document.placements), "Observatory complete.",
               "Lost meridian tread, key, bearing or copper gore.", [])
        from . import victoria
        yield ("victoria", victoria.intact(document.placements), "Ravine conservatory complete.",
               "Lost bridge key, iron bow, sash, heating duct, palm or citrus stair.", [])
        from . import palmenhof
        yield ("palmenhof", palmenhof.intact(document.placements), "North palm court complete.",
               "Missing garden arch, glass, tree, firebed or rise.", [])
        from . import minnesang
        yield ("minnesang", minnesang.intact(document.placements), "Choir palace complete.",
               "Lost crossing or hall key, canopy, stair, stall or pipe.", [])
        yield ("bergkristall", bergkristall.intact(document.placements), "Opera garden complete.",
               "Missing garden key, shell, fruit, pendant, bench or stair.", [])
        yield ("undine", undine.intact(document.placements), "Thermal suites complete.",
               "Missing bath arcade, font, weir, tread or vault stone.", [])
        yield ("echo", echo.intact(document.placements), "Music palace complete.",
               "Missing music arcade, barrel, stair, resonator, dais or organ fabric.", [])
        yield ("melusine", melusine.intact(document.placements), "Terraces complete.",
               "Missing orangery, promenade, grotto key or quay fabric.", [])
        yield ("kundry", kundry.intact(document.placements), "Fly tower complete.",
               "Missing workshop key, lift tackle, stair, costume or roof stone.", [])
        yield ('lohengrin', lohengrin.intact(document.placements), 'Cliff theatre complete.',
               'Lost theatre arcade, seating, vault, stair or royal box.', [])
        from . import hesperides
        yield ("hesperides", hesperides.intact(document.placements), "Citrus galleries complete.",
               "Lost arcade key, flue, stair or glazed barrel.", [])
        yield ("coachcourt", coachcourt.intact(document.placements), "Coach court complete.",
               "Lost ramp, arcade or rotunda fabric.", [])
        yield ('carriage', carriage.intact(document.placements), 'Royal bridge and return stairs complete.',
               'Missing gate wedge, arcade key, step or turn.', [])
        from . import belvedere
        yield ("lake_stair", belvedere.intact(document.placements), "Lake stair and lantern complete.",
               "Broken stair or summit vault.", [])
        yield ("throne_hall", throne.intact(document.placements), "Royal vaults, orders, mosaic and twin stairs complete.",
               "Lost royal order, vault, mosaic, throne or stair course.", [])
        yield ('singers_hall', intact(document.placements), 'Palas arcades keyed and vault closed.',
               'Missing arcade key or broken vault joint.', [])
    if _form.name == EIFEL:
        from . import river_kitchen
        from . import eltz_bakery
        from . import eltz_toll
        from . import eltz_banquet
        from . import eltz_mint
        from . import wollhof
        from . import muenzhaus
        from . import weinhaus
        from . import federspiel
        from . import schatz
        from . import gericht
        from . import lanzen
        from . import kasse
        from . import schoeffen
        from . import herdburg
        yield ("herdburg", herdburg.intact(document.placements), "Banquet service complete.",
               "Lost kitchen key, flue, spit, hoist, table or stair.", [])
        yield ("schoeffen", schoeffen.intact(document.placements), "Family courts complete.",
               "Missing gaol ironwork, court furniture, bearing fin, tier, tread or key.", [])
        yield ("kasse", kasse.intact(document.placements), "Audit gallery complete.",
               "Missing suspension, vault key, table, stair or coffer.", [])
        yield ("lanzen", lanzen.intact(document.placements), "Armoury complete.",
               "Missing shield, lance, gate corbel, key or tread.", [])
        yield ("gericht", gericht.intact(document.placements), "Jury bridge, tribunal and cells complete.",
               "Lost court arch, grille, bench, stair or conch stone.", [])
        from . import eidburg
        yield ("eidburg", eidburg.intact(document.placements), "Oath bridge and regalia complete.",
               "Lost arch, seat, seal, guard stair or lift part.", [])
        from . import thalermill
        yield ("thaler", thalermill.intact(document.placements), "Coin works complete.",
               "Lost mint arch, stair, flue or screw assembly.", [])
        from . import zeughaus
        yield ("zeughaus", zeughaus.intact(document.placements), "Proof hall and mail complete.",
               "Lost armoury key, tread, wheel, hanging mail or target.", [])
        yield ("schatz", schatz.intact(document.placements), "Strongrooms and lift complete.",
               "Lost treasury key, mullion, coffer lid, lift member or step.", [])
        yield ("federspiel", federspiel.intact(document.placements), "Hawking palace complete.",
               "Lost perch, lure, key, cap or tread.", [])
        yield ("weinhaus", weinhaus.intact(document.placements), "Cellar flights, arches, casks and sluices complete.",
               "Lost wine-house key, tread, stave or trough.", [])
        yield ("muenzhaus", muenzhaus.intact(document.placements), "Bullion arcade and screw presses complete.",
               "Lost mint arch, assay stair or press component.", [])
        yield ("wollhof", wollhof.intact(document.placements), "Pack road, cloth halls and counting house complete.",
               "Lost exchange key, measure, board or stair stone.", [])
        yield ("silbergrat", eltz_mint.intact(document.placements), "Mint vaults, dies and bridge complete.",
               "Missing mint key, die stone or bridge rise.", [])
        yield ("high_kitchen", eltz_banquet.intact(document.placements), "Serving bridge and hoods complete.",
               "Missing kitchen key or hood leaf.", [])
        yield ("pfennig_house", eltz_toll.intact(document.placements), "Treasury keyed and flights complete.",
               "Lost treasury arch key or stair tread.", [])
        yield ("bread_quay", eltz_bakery.intact(document.placements), "Bread quay keyed and stair complete.",
               "Lost bread quay key or service step.", [])
        from . import river_gallery
        yield ("river_gallery", river_gallery.intact(document.placements), "Gallery keyed and stair complete.",
               "Missing river arcade key, buttress cap or stair stone.", [])
        yield ("river_kitchen", river_kitchen.intact(document.placements), "Quay and cookhouse keyed.",
               "Missing quay tread or kitchen keystone.", [])
        from .kempenich import intact
        yield ('family_house', intact(document.placements), 'Vaults keyed and vice complete.',
               'Lost key, newel or tread.', [])
        from .burgeltz import south_bearing
        yield ("south_bearing", south_bearing(document.placements), "South strip footings seated on stepped rock.",
               "Broken foundation course or unsupported south ledge.", [])
    yield from castleworks.checks(document.placements)
    tips=[p.position[1]+p.dimensions[1]/2 for p in document.placements if p.role=='pinnacle']
    h=document.request.height or _form.defaults[1]
    yield ('castle_skyline', bool(tips) and abs(max(tips)-h)<1.e-6,
           'The tallest finial crowns the specified skyline.', 'Missing summit finial.', [])
