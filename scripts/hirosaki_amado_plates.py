"""python -m scripts.hirosaki_amado_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki_amado import members, SITES, H, Z
from .inuyama_dolls_plates import rig
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = {}
    def stream():
        bay = -1
        for i,(r,m) in enumerate(members()):
            if r=='sheave':
                bay += 1
            if bay>=0:
                role = {'flange':'sheave','mark':'sheave','strap':'shutter'}.get(r,r)
                groups.setdefault((bay,role),[]).append(i)
            yield r,m
    export(path,stream)
    def populate(doc,nodes,ids,anim,accessor):
        anim['name'] = 'Snow front'
        t = np.linspace(0,24,577)
        clock = accessor(t[:,None],'SCALAR')
        roots = doc['scenes'][0]['nodes']
        moved = set()
        for i,((bay,r),g) in enumerate(groups.items()):
            lift = 2.4*np.sin(np.pi*np.clip((t-.5*bay)/15,0,1))**2
            zero = t*0
            children = [ids[n] for n in g]
            moved.update(children)
            parent = dict(name=f'{r}_{bay}',children=children)
            if r in ('sheave','haul','fall'):
                nodes.append(dict(children=children,translation=[0,-H,-Z]))
                parent.update(children=[len(nodes)-1],translation=[0,H,Z])
            if r=='sheave':
                target = 'rotation'
                out = accessor(np.column_stack([np.sin(lift),zero,zero,np.cos(lift)]),'VEC4')
            elif r in ('haul','fall'):
                target = 'scale'
                ratio = 1+lift/(-3.1 if r=='haul' else .65)
                out = accessor(np.column_stack([zero+1,ratio,zero+1]),'VEC3')
            else:
                target = 'translation'
                out = accessor(np.column_stack([zero,lift if r=='shutter' else -lift,zero]),'VEC3')
            roots.append(len(nodes))
            anim['channels'].append(dict(sampler=i,target=dict(node=len(nodes),path=target)))
            anim['samplers'].append(dict(input=clock,output=out,interpolation='LINEAR'))
            nodes.append(parent)
        roots[:] = [r for r in roots if r not in moved]
    rig(path,populate)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='ecf6ff',ice='487390',bank='d4e5ee',mat='dcc691',border='245357',
                  paper='ffda87',shutter='af3621',strap='332632',sheave='bd7a29',mark='ffefaa',
                  flange='dc8a23',spindle='7f3921',drop='c58547',tusk='e53917',bush='354857',
                  cord='ffe399',fall='ffe399',haul='ffe399',weight='384860',track='49231a')
    path = OUT/'hirosaki_amado.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.41,-1],[0,19,-3],101,None),
             ('interior',[.57,.4,-1],[0,3,-30],12,None),
             ('section',[-1,.01,.01],[0,23,-7],68,None),
             ('joinery',[.69,.46,-1],[0,H,Z],2.95,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==1:
            return (abs(x)<6.3)&(z<-26)&(y<6.7)&(z>-32.35) | (roles=='bank')
        if i==2:
            return (x>-.2)&(x<5) | np.isin(roles,['bank','ice','ridge','lintel','keta'])
        if i==3:
            keep = (abs(x)<1)&np.isin(roles,['drop','spindle','tusk','bush','sheave','flange','mark','cord'])
            tri[roles=='tusk'] += [0,0,-.64]
            tri[roles=='drop',:,0] += np.sign(x[roles=='drop',None])*.57
            tri[roles=='cord'] += [0,.35,0]
            return keep
        return np.ones(len(x),bool)
    compare('hirosaki_amado',tri,rgb,views,filters)


if __name__=='__main__':
    main()
