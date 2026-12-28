"""Québécois sugar shack with a vented break in the main roof ridge."""
from math import ceil
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('sugarshack', '1.0.0', 'Québécois Sugar Shack Architect')
PRODUCT = STYLE = 'quebec-maple-sugar-shack'
VARIANTS = ('cedar-and-galvanized', 'barn-red-and-charcoal')
VENTS = ('open-monitor', 'louvered-monitor')
KINDS = dict(stone='foundation', siding='wall', casing='ornament', glass='window',
             frame='beam', sheet='roof', louver='ornament')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(stone='granite', glass='window-glass', sheet='galvanized-steel')
FORMS = {PRODUCT: form(PRODUCT, 'Timber maple boiling shed with a raised steam monitor.',
                       (6., 5.2, 10.), VARIANTS, KINDS.keys() - {'louver'}, lines={'vent': VENTS},
                       size=dict(width=(5., 8.), height=(4.8, 6.2), depth=(7., 15.)))}
random_controls = controls_for(sys.modules[__name__])
FLOOR, HEAD, DOOR, THROAT = .22, 2.32, 1.28, .36


def spans(a, b, limit):
    n = max(1, ceil((b-a)/limit))
    return ((a+(b-a)*i/n, a+(b-a)*(i+1)/n) for i in range(n)) if b-a > 1e-7 else ()


class SugarShack(Poem):
    module = sys.modules[__name__]
    SIZE = (4.8, 15.)

    def compose(self):
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict(stone=(114, 108, 99, 255), siding=(142, 49, 40, 255) if red else (148, 109, 73, 255),
                            casing=(226, 215, 187, 255) if red else (105, 74, 46, 255),
                            glass=(57, 81, 85, 255), frame=(101, 72, 50, 255),
                            sheet=(61, 66, 70, 255) if red else (153, 166, 170, 255), louver=(92, 66, 48, 255))
        a, b = self.w/2, self.d/2
        x, z = a-.28, b-.30
        ridge = self.h-.80
        eave = ridge-(ridge-2.76)*self.vary('pitch', .09)
        slope = lambda u: ridge-(ridge-eave)*abs(u)/a
        monitor = 1.25 if self.d < 10 else 1.85
        vent_top = self.h-.23

        def wall(edge, plane, sign, axis, openings, top):
            def bar(role, l, r, lo, hi, near, far):
                p, q = sorted((plane-sign*near, plane-sign*far))
                if axis == 'x':
                    self.member(role,l,r,lo,hi,p,q)
                else:
                    self.member(role,p,q,lo,hi,l,r)

            cuts = sorted({0., FLOOR, top, *(y for _,_,s,t in openings for y in (s,t))})
            for lo,hi in zip(cuts,cuts[1:]):
                stone = hi <= FLOOR
                cursor = -edge
                for l,r in [(l,r) for l,r,s,t in openings if s <= lo and hi <= t]+[(edge,edge)]:
                    for p,q in spans(cursor,l,.54 if stone else .19):
                        bar('stone' if stone else 'siding',p+.001,q-.001,lo,hi,0,.16 if stone else .09)
                        if not stone and q+.01 < l:
                            bar('siding',q-.023,q+.008,lo,hi,-.022,.01)
                    cursor = r
            for l,r,s,t in openings:
                for p,q in ((l-.065,l),(r,r+.065)):
                    bar('casing',p,q,max(s,FLOOR),t,-.055,.04)
                bar('casing',l-.065,r+.065,t,t+.072,-.055,.04)
                if s:
                    bar('casing',l-.07,r+.07,s-.065,s,-.075,.04)
                    bar('glass',l,r,s,t,.048,.059)
                    bar('casing',(l+r)/2-.016,(l+r)/2+.016,s,t,.008,.05)
                else:
                    bar('stone',l,r,0,FLOOR,-.17,.10)

        wall(x,-z,-1,'x',[(-DOOR/2,DOOR/2,0,HEAD)],eave)
        wall(x,z,1,'x',[],eave)
        for sign in (-1,1):
            windows = [((p+q)/2-.42,(p+q)/2+.42,1.12,2.13) for p,q in spans(-z,z,3.1)]
            wall(z,sign*x,sign,'z',windows,slope(x)-.04)
            for p,q in spans(-x,x,.18):
                self.mesh('siding',hull([(u,y,sign*v) for u in (p+.001,q-.001)
                                         for v in (z-.09,z) for y in (eave,slope(u)-.03)]))

        # The center roof segment stops at the curb: no sheet bridges the steam throat.
        def roof(x0,y0,x1,y1,z0,z1,face):
            self.roof_plane('sheet',[(x0,y0,z0),(x0,y0,z1),(x1,y1,z1),(x1,y1,z0)],
                            thickness=.004, course=.72, piece=.57, rafter='frame',
                            spacing=.63, section=(.07,.13), face=face)

        for sign in (-1,1):
            for l,r,cut in ((-b,-monitor,0),(-monitor,monitor,THROAT),(monitor,b,0)):
                roof(sign*a,eave,sign*cut,slope(cut),l,r,'main')
            roof(sign*.59,vent_top,0,self.h,-monitor-.13,monitor+.13,'hood')
            l, r = sorted((sign*THROAT,sign*(THROAT+.075)))
            self.member('frame',l,r,slope(THROAT)-.08,slope(THROAT)+.10,-monitor,monitor)
            self.member('frame',l,r,vent_top-.075,vent_top,-monitor,monitor)
            for p,q in spans(-monitor,monitor,.95):
                self.member('frame',l,r,slope(THROAT),vent_top,p,p+.07)
                if self.line('vent') == VENTS[1]:
                    for lo,hi in spans(slope(THROAT)+.11,vent_top-.081,.14):
                        self.mesh('louver',hull([(sign*(THROAT+u),lo+v,t) for t in (p+.07,q)
                                                  for u,v in ((.09,0),(.09,.023),(-.03,(hi-lo)*.56),(-.03,(hi-lo)*.56+.023))]))
            self.member('frame',l,r,slope(THROAT),vent_top,monitor-.07,monitor)
        for end in (-monitor,monitor-.07):
            self.member('siding',-THROAT,THROAT,ridge-.13,vent_top,end,end+.07)
        return self.document(dict(vent=self.line('vent'), throat_width=2*THROAT, door=[DOOR, HEAD-FLOOR]))


def build_document(request):
    return SugarShack(request).compose()


def rule_checks(document, _form):
    half_run = 1.25 if SugarShack(document.request).d < 10 else 1.85
    blocked = [p.id for p in document.placements if p.role == 'sheet' and p.parameters.get('face') == 'main'
               and abs(p.position[0])-p.dimensions[0]/2 < THROAT-.04
               and abs(p.position[2])-p.dimensions[2]/2 < half_run-1e-6]
    yield ('open_steam_throat', not blocked, 'The raised monitor has an unobstructed roof throat.',
           'Main roof panels block the monitor throat.', blocked)
