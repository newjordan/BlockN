"""python -m scripts.kiso_ikada_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kiso_ikada import members, GRADE
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='367384',pier='683629',rail='d8381b',deck='e19957',brace='b54320',
                  hinoki='ffd98a',tooth='a62b1a',saddle='bf6329',bonnet='e3aa65',axle='3f515d',
                  pawl='bd301b',runner='d4662a',outrigger='a73721',hanger='f19944',hashira='933223')
    path = OUT/'kiso_ikada.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.56,.48],[0,19,0],151,None),
             ('interior',[1,.34,.42],[-26,18,0],26,None),
             ('section',[0,0,-1],[0,24,0],91,(2,-.2)),
             ('joinery',[.47,.47,-1],[1.25,1,0],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z)<10)&(y<32)&(x<-19)
        if i==2:
            return abs(z)<11.1
        if i==3:
            tri[:] = (tri-GRADE[:3,3])@GRADE[:3,:3]-[8,0,4]
            u,v,w = tri.mean(1).T
            keep = ((u>-.65)&(u<3.3))&(abs(w)<1)&np.isin(roles,['saddle','bonnet','axle','pawl','tooth'])
            tri[keep&(roles=='bonnet'),:,1] += 1.1
            tri[keep&(roles=='axle'),:,2] -= 1.65
            tri[keep&(roles=='pawl'),:,1] += .45
            return keep
        return np.ones(len(x),bool)
    compare('kiso_ikada',tri,rgb,views,filters)


if __name__=='__main__':
    main()
