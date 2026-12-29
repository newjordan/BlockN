"""python -m scripts.hida_joruri_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_joruri import members, BANKS, pivot, P
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(r,m) in enumerate(members()):
            if r=='pin':
                groups.append([])
            if groups:
                groups[-1].append(i)
            yield r,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Mountain curtains'
        time = np.linspace(0,8,193)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for n,group in enumerate(groups):
            x,s = BANKS[n//6]
            i = n%6
            p = pivot(x,s,i)
            children = [ids[k] for k in group]
            moved.update(children)
            for k in children:
                mat = nodes[k]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            # Child origins reside on the preceding leaf's distal barrel.
            if i:
                nodes[-1]['children'].append(len(nodes))
            else:
                roots.append(len(nodes))
            a = -s*(1 if not i else 2*(-1)**i)*.53*(1-np.cos(time*np.pi*(1 if x>0 else .5)))
            q = np.column_stack([0*time,np.sin(a/2),0*time,np.cos(a/2)])
            anim['channels'].append(dict(sampler=n,target=dict(node=len(nodes),path='rotation')))
            anim['samplers'].append(dict(input=clock,output=accessor(q,'VEC4'),interpolation='LINEAR'))
            nodes.append(dict(children=children,translation=[-s*P,0,0] if i else p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(soseki='aea28d',hashira='89442a',nuki='ce7340',sashihijiki='ad4421',
                  masu='ffc076',makito='cd783c',keta='e0a259',bar='56332b',nio='c04b2c',
                  gold='ffd54b',hair='29222a',skirt='476861',dais='b59672',fascia='e3b987')
    COLORS.update(pin='ffbc32',tongue='108781',heel='c84b23',stile='542729',foil='ffda73',
                  pine='266157',snow='fff1d9',lake='24487b',foam='7acbd6',sun='cb2921',
                  fringe='6c2755',seat='b94729',board='e6b274',ground='9b9380',pier='736459')
    path = OUT/"hida_joruri.glb"
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.57,-1],[0,8,-10],88,None),
             ('interior',[-.26,.22,-1],[17,11,-1],37,(2,-6)),
             ('section',[1,.27,-.52],[17,11,-2],36,(0,17)),
             ('joinery',[.55,.44,-1],[3,.2+3,-7.6],7.8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (x>0)&(z>-6)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (x>0)&(z>-12)
        if i==3:
            keep = (abs(x-3)<.45)&(abs(z+7.6)<.3)&np.isin(roles,['pin','tongue','heel'])
            tri[roles=='tongue'] += [1,0,0]
            tri[roles=='heel'] -= [1,0,0]
            return keep
        return y>-3
    compare('hida_joruri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
