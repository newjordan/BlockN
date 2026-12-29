"""python -m scripts.echigo_yuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.echigo_yuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rail='169186',tooth='c54b23',kusabi='ffc243',scissor='db642c',gold='ffbe41',
                  hashira='b1321a',paper='ffe7ab',snow='f2faff',ice='cfdfef',frost='e3eefb',
                  chigi='b93b1e',bank='738295',heel='edac37',tie='a62c17',handrail='c42816')
    path = OUT/'echigo_yuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.54,-.62],[0,16,29],101,None),
             ('interior',[.78,.32,-1],[0,17,30],40,None),
             ('section',[0,0,-1],[0,19,58],42,None),
             ('joinery',[.65,.42,-1],[8,15.59,.5],4.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z<44)&(z>16)&~((x>0)&(roles=='taruki'))&~np.isin(roles,['snow','ice','frost','rail','foot','tooth','kusabi','gablebar'])
        if i==2:
            return (abs(z-58)<.6)|(((z>46)&(z<74))&np.isin(roles,['board','plinth','ridge','bank','purlin']))
        if i==3:
            keep = (abs(x-8)<.6)&(z>=0)&(z<=1)&np.isin(roles,['tooth','rail','kusabi'])
            # Exclude coincident end faces from the two neighbouring rail lengths.
            ends = keep & (roles=="rail") & ((z==0)|(z==1))
            a,b,c = tri[ends].transpose(1,0,2)
            keep[ends] = np.cross(b-a,c-a)[:,2]*(z[ends]-.5)>0
            tri[roles=='tooth'] += [0,.88,0]
            keys = keep & (roles=='kusabi')
            pairs = tri[keys].reshape(2,-1,3,3)
            for key in pairs:
                key += [1,-.27,0] if key[:,:,1].max()>14.53 else [-1,-.46,0]
            tri[keys] = pairs.reshape(-1,3,3)
            return keep
        return np.ones(len(x),bool)
    compare('echigo_yuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
