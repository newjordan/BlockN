"""python -m scripts.kiso_fold_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_fold import members, L
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        start = None
        for i,(role,m) in enumerate(members()):
            if role in ('root','elbow','pintle'):
                if start is not None:
                    groups.append((start,i,pivot,kind))
                start = None if role=='pintle' else i
                pivot = m.bounds.mean(0)
                kind = role
            yield role,m
    export(path,stream)

    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Fold upstream'
        t = np.linspace(0,4,129)
        a = 1.25*np.sin(np.pi*t/4)**2
        clock = accessor(t[:,None],'SCALAR')
        zero = np.zeros_like(a)
        spins = {d:accessor(np.column_stack([zero,d*np.sin(a/2),zero,np.cos(a/2)]),'VEC4') for d in (-1,1)}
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
            channel('rotation',spins[-1 if kind=='root' else 1])
            if kind=='elbow':
                delta = np.column_stack([L*(np.cos(a)-1),zero,L*np.sin(a)])
                channel('translation',accessor(delta+pivot,'VEC3'))
            roots.append(len(nodes))
            nodes.append(dict(children=children,translation=pivot.tolist()))
        roots[:] = [i for i in roots if i not in moved]
    rig(path,populate)
    print(len(groups),'gate links')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='428790',log='dea65e',column='af351e',rail='be3020',
                  head='ae4121',washer='1a837c',pintle='793314',boom='d4792b',
                  root='ac3318',elbow='138782',knuckle='ae3925',pin='ffb618',
                  tooth='ad4526',king='b33920',hijiki='cf4228',masu='ffc266')
    path = OUT/'kiso_fold.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.64,.87,-1],[0,9,0],177,None),
             ('interior',[.54,.42,-1],[5,1,0],15,None),
             ('section',[1,.03,.02],[0,12,0],31,None),
             ('joinery',[.64,.6,-1],[0,.78,0],2.55,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x-6)<9)&(abs(z)<5)&(y<4.4)&~np.isin(roles,['board','joist','river','log'])
        if i==2:
            return ((abs(x)<4)|np.isin(roles,['ridge','keta','joist','rail']))&(abs(z)<7)&(roles!='log')
        if i==3:
            keep = (abs(x)<1)&(abs(z)<1)&np.isin(roles,['head','washer','kusabi','root','pintle','foot'])
            tri[roles=='kusabi'] += [ .74,.55,0]
            tri[roles=='washer'] += [0,1,0]
            tri[roles=='root'] += [-.85,.17,0]
            return keep
        return np.ones(len(x),bool)
    compare('kiso_fold',tri,rgb,views,filters)


if __name__=='__main__':
    main()
