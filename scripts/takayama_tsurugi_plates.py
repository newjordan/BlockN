"""python -m scripts.takayama_tsurugi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_tsurugi import members, SITES
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r==('pivot' if len(groups)%2 else 'runner'):
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Sword dance'
        t = np.linspace(0,12,289)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,(x,z) in enumerate(SITES):
            base = np.array([x,0,z])
            lift,dance = len(nodes),len(nodes)+1
            for j in range(2):
                children = [ids[n] for n in groups[2*i+j]]
                moved.update(children)
                for n in children:
                    mat = nodes[n]['matrix']
                    mat[12:15] = (mat[12:15]-base).tolist()
                nodes.append(dict(children=children))
            nodes[lift]['translation'] = base.tolist()
            nodes[lift]['children'].append(dance)
            roots.append(lift)
            # A wave of lifts, each with one full turn during the high dwell.
            u = np.clip((t-i*.5)/6,0,1)
            h = 2.8*np.sin(np.pi*np.minimum(1,np.minimum(u,1-u)*4)/2)**2
            a = np.pi*np.clip(2*u-.5,0,1)*(-1)**i
            for node,kind,out in [(lift,'translation',np.column_stack([0*h,h,0*h])+base),
                                  (dance,'rotation',np.column_stack([0*a,np.sin(a),0*a,np.cos(a)]))]:
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=node,path=kind)))
                anim['samplers'].append(dict(input=clock,output=accessor(out,'VEC3' if node==lift else 'VEC4'),interpolation='LINEAR'))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='aaa092',guidestock='159685',stile='ce632a',runner='f8bc68',cross='ffce22',fore='b63218',
                  silk='ca3021',indigo='233654',gold='ffbc24',wheel='422727',pillar='b92917',mask='fff6da',blade='caeefe')
    path = OUT/'takayama_tsurugi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.65,.59,-1],[0,9,0],91,None),
             ('interior',[.45,.28,-1],[7,5.5,-23],14,None),
             ('section',[0,0,-1],[0,12,0],73,(2,0)),
             ('joinery',[-.78,.65,-1],[4.57,5.5,-25],3.5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x-7)<5)&(abs(z+23)<5)&~np.isin(roles,["kawara","fascia","ridge","taruki"])&~((z<-26)&(y>2))
        if i==3:
            keep = (abs(x-4.25)<1.3)&(abs(z+25)<.7)&np.isin(roles,['runner','guidestock','cross','fore','stile'])
            tri[roles=='cross'] -= [1,0,0]
            tri[roles=='fore'] -= [0,0,1]
            tri[roles=='guidestock'] += [0,.9,0]
            tri[roles=='runner'] += [0,1.3,0]
            return keep
        return y>-2
    compare('takayama_tsurugi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
