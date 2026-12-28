"""python -m scripts.awa_ai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_ai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(indigo='194ea4',resist='bbf5fb',dye='192757',vat='ba6c37',stock='e18d41',
                  shoe='cf5124',strap='22918f',heel='256962',neck='ffbb68',wheel='db9038',
                  journal='7c3425',crest='f5ae28',hashira='bf562f',capital='ffa143',
                  rafter='ca8744',fall='f9cb68',cord='f9cb68',ballast='577f86',renji='255078')
    path = OUT/'awa_ai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.54,1],[0,16,-9],169,None),
             ('interior',[1,.36,.45],[0,15,0],23,None),
             ('section',[0,0,1],[0,25,0],40,None),
             ('joinery',[.68,.48,1],[3,22.2,4.5],3.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            beam = (roles=="girder")
            tri[beam,:,2] = np.clip(tri[beam,:,2],-6,6)
            return (abs(x)<7)&((abs(z)<6)|beam)&(y<24)&~np.isin(roles,["kawara","rafter","fascia","ishi","arm","renji","plate","nuki","sling"])&((x<5)|(roles!="hashira"))
        if i==2:
            return (abs(x)<14.1)&(((z<6)&(z>-1))|np.isin(roles,["girder","plate"]))
        if i==3:
            keep = (abs(x-3)<1)&(abs(z-4.5)<1)&np.isin(roles,['stock','shoe','strap','heel','neck','wheel','journal'])
            tri[keep&(z>4.5)&(roles!='journal'),:,2] += .58
            tri[keep&(roles=='shoe')&(z>4.5),:,1] -= .35
            tri[keep&(roles=='heel')&(z>4.5),:,1] -= .54
            tri[keep&(roles=='journal'),:,2] += .87
            return keep
        return np.ones(len(tri),bool)
    compare('awa_ai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
