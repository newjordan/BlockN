"""python -m scripts.kyoto_gozan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kyoto_gozan import members, L
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role in ('heel','wrist','cup','bearing'):
                if start is not None:
                    groups.append((start,i,pivot,kind))
                start = None if role=='bearing' else i
                pivot = m.bounds.mean(0) - [0,L if role=="wrist" else 0,0]
                kind = role
            yield role,m
    export(path,stream,emission={"flame":[1,.32,.01]})

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Lower torches'
        t = np.linspace(0,4,129)
        a = .68*np.sin(np.pi*t/4)**2
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spins = {d:accessor(np.column_stack([d*np.sin(a/2),zero,zero,np.cos(a/2)]),'VEC4') for d in (-1,1)}
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for start,end,pivot,kind in groups:
            children = [ids[i] for i in range(start,end)]
            moved.update(children)
            for i in children:
                mat = nodes[i]['matrix']
                mat[12:15] = (mat[12:15]-pivot).tolist()
            def channel(target,out):
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=target)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='STEP'))
            if kind=='cup':
                delta = np.column_stack([zero,2*L*(np.cos(a)-1),zero])
                channel('translation',accessor(delta+pivot,'VEC3'))
            else:
                channel('rotation',spins[-1 if kind=='heel' else 1])
            if kind=='wrist':
                delta = np.column_stack([zero,L*(np.cos(a)-1),-L*np.sin(a)])
                channel('translation',accessor(delta+pivot,'VEC3'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'ladder links')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(flame='ff931a',bowl='b53517',outer='b62e19',inner='157e78',
                  draw='ffb52c',stub='863721',flange='109893',stile='c94019',
                  rung='ebae55',mast='914129',hashira='bf3216',rail='da4318',
                  masu='fdb950',hijiki='aa2814',makito='15685e',axle='efac43')
    path = OUT/'kyoto_gozan.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.48,-1],[0,28,-14],211,None),
             ('interior',[.75,.32,-1],[0,37,-3],29,None),
             ('section',[1,0,0],[0,29,0],64,None),
             ('joinery',[1,.62,-1],[1.22,37.1,-8],3.96,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<6)&(y>26)&(tri[:,:,1].max(1)<46.1)&(z<10)
        if i==2:
            return (abs(x)<2)|((abs(x)<17)&np.isin(roles,['ridge','loft','nuki','rail','joist']))
        if i==3:
            keep = (abs(x)<1.6)&(abs(z+8)<1)&(abs(y-37)<.6)&((roles=='axle')|((x>0)&(x<1.5)&np.isin(roles,['outer','inner','flange','stub','draw','return'])))
            tri[roles=='flange'] += [.46,0,0]
            tri[roles=='draw'] += [.87,-.32,-.5]
            tri[roles=='return'] += [.87,-.32,.5]
            tri[roles=='inner'] += [0,.86,0]
            return keep
        return np.ones(len(x),bool)
    compare('kyoto_gozan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
