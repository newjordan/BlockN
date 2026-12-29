"""python -m scripts.fukui_wagasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.fukui_wagasa import A, architecture, groups
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    plan = []
    def stream():
        n = 0
        for item in architecture():
            yield item
            n += 1
        for i,name,p,a,stock in groups():
            start = n
            for item in stock:
                yield item
                n += 1
            plan.append((i,name,p,a,range(start,n)))
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Rain flowers'
        time = np.linspace(0,8,577)
        clock = accessor(time[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,name,p,a,group in plan:
            t = A+.36*(1-np.cos(time*np.pi/4*(1+i%3)))
            children = [ids[n] for n in group]
            moved.update(children)
            for n in children:
                mat = nodes[n]['matrix']
                mat[12:15] = (mat[12:15]-p).tolist()
            def track(kind,data):
                out = accessor(data,'VEC4' if kind=='rotation' else 'VEC3')
                anim['channels'].append(dict(sampler=len(anim['samplers']),target=dict(node=len(nodes),path=kind)))
                anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            if name in ('runner','brace'):
                track('translation',p+np.outer(5*(np.sin(A)-np.sin(t)),[0,1,0]))
            if name in ('rib','brace'):
                h = (t-A)*(.5 if name=='brace' else -.5)
                track('rotation',np.column_stack([np.outer(np.sin(h),[-np.sin(a),0,np.cos(a)]),np.cos(h)]))
            if name=='skin':
                # Affine stand-in for gathering paper; keep hem over the tips.
                r = (1+5*np.cos(t))/(1+5*np.cos(A))
                y = r*np.tan(t)/np.tan(A)
                track('scale',np.column_stack([r,y,r]))
                track('translation',p+np.outer(.1+np.tan(t)-y*(.1+np.tan(A)),[0,1,0]))
            roots.append(len(nodes))
            nodes.append(dict(name=f'{name}.{i}',children=children,translation=p.tolist()))
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='c26a26',drift='ffbf25',eye='179788',bush='4c3549',collar='972920',shaft='ad572b',
                  bamboo='ebad48',stay='ffcb83',foil='ffbc25',crimson='ed3024',ivory='fff5ce',azure='047797',
                  plum='84224d',court='433c53',finial='fcc23e')
    path = OUT/'fukui_wagasa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.6,-1],[0,9,0],94,None),
             ('interior',[.45,-.36,-1],[0,9,-27],14,None),
             ('section',[0,0,-1],[0,14,-27],77,(2,-27)),
             ('joinery',[.54,.65,-1],[1,8.45,-27],1.4,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<7)&(abs(z+27)<7)&(y>0)&~((z<-27)&np.isin(roles,['plum','foil','ivory']))
        if i==3:
            keep = (abs(x-1)<.34)&(abs(z+27)<.23)&(abs(y-8.43)<.19)&np.isin(roles,['fork','drift','bush','eye'])
            tri[roles=='drift'] -= [0,0,.46]
            tri[roles=='eye'] += [.34,.24,0]
            tri[roles=='bush'] += [0,.35,0]
            return keep
        return y>-1
    compare('fukui_wagasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
