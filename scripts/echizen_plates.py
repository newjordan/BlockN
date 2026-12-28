"""python -m scripts.echizen_plates"""
import numpy as np
from core.architecture.echizen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stave='d49553',water='438a96',kozo='e9c780',hoop='333d44',
                  mast='923721',sheet='f8efcf',bucket='c98242',spoke='eab960',
                  helve='b94e29',nose='b94e29',jaw='bd5429',pestle='ebad62',
                  horn='edb576',tongue='edb576',bridge='edb576',kusabi='25ceac',
                  cam='edb745',pulp='fff4ce',tappet='30bbad',felloe='ae542e')
    path = OUT/'echizen.glb'
    export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.76,-1],[0,4,2],70,None),
             ('interior',[.6,.73,-1],[19,3,-2],17,(2,-8)),
             ('section',[0,0,-1],[19,5,0],21,(2,-9.4)),
             ('joinery',[.74,.62,-1],[21.57,4,-7.75],1.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles!="rafter")&(tri[:,:,0].max(1)>11)&(tri[:,:,1].max(1)<7.7)&(tri[:,:,2].min(1)<7)
        if i==2:
            return (tri[:,:,0].max(1)>11)&(tri[:,:,2].min(1)<-4.7)
        if i==3:
            keep = (x>11)&(z<-7.3)&np.isin(roles,['helve','jaw','nose','tongue','horn','pestle','bridge','kusabi'])
            tri[keep&(roles=='kusabi'),:,2] -= .46
            tri[keep&(roles=='kusabi'),:,1] += .19
            tri[keep&np.isin(roles,['helve','jaw','nose']),:,1] -= .19
            tri[keep&np.isin(roles,['tongue','horn','bridge','pestle']),:,1] += .19
            return keep
        return np.ones(len(tri),bool)
    compare('echizen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
