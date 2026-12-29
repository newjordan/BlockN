"""python -m scripts.matsue_shinji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_shinji import members, STARTS, SPAN
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='pivot':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Lake moon'
        time = np.linspace(0,10,241)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        assert len(groups)==6*len(STARTS)
        for j,group in enumerate(groups):
            i,k = divmod(j,6)
            p = np.array([STARTS[i]+k*SPAN,0,-22])
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            u = np.clip((np.minimum(time,10-time)-i*.5)/3,0,1)
            a = np.deg2rad(60)*u*u*(3-2*u)*(-1)**k*(1 if k else .5)
            zero = np.zeros_like(a)
            out = accessor(np.column_stack([zero,np.sin(a),zero,np.cos(a)]),'VEC4')
            anim['channels'].append(dict(sampler=j,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            (nodes[-1]['children'] if k else roots).append(len(nodes))
            nodes.append(dict(children=children,translation=[SPAN,0,0] if k else p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='32627b',island='999577',lake='198c98',foam='ffda95',moon='ffcb47',
                  night='172852',pivot='dca531',eye='ba4c24',tongue='e5973d',stile='a96734',
                  drift='298485',rim='d33423',tatami='cebf80')
    path = OUT/'matsue_shinji.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.36,.51,-1],[20,8,10],125,None),
             ('interior',[-.72,.54,-1],[0,10,0],17,(2,-3.4)),
             ('section',[.08,.13,-1],[9,2,-22],9,(2,-22)),
             ('joinery',[.63,.5,-1],[4.8,2.1,-22],3.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<13)&(abs(z)<12)&(y<14)&~np.isin(roles,['plaster','kawara','taruki','renji','fascia','sill','cap','gable','barge'])
        if i==2:
            return (abs(x-9)<6)&(abs(z+22)<.2)&(y>0)
        if i==3:
            keep = (abs(x-4.8)<.7)&(abs(z+22)<.2)&(abs(y-2.1)<1.2)&np.isin(roles,['eye','pivot','tongue','drift','stile'])
            for r,d in [('eye',.18),('tongue',.42),('stile',.6),('drift',.88)]:
                mask = keep&(roles==r)
                side = np.sign(x[mask]-4.8) if r!='eye' else np.where(abs(y[mask]-2.1)<.4,1,-1)
                tri[mask,:,0] += (side*d)[:,None]
                if r=='drift':
                    tri[mask,:,1] += .32
            return keep
        return y>-5
    compare('matsue_shinji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
