"""python -m scripts.sagardotegi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sagardotegi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='d5683c',ochre='e47c49',rust='bc4933',pier='982917',screen='297459',
                  rail='cc4623',stud='b33220',lever='ffab42',rung='bd5624',heel='964327',
                  hub='ffab42',butt='ffab42',axle='59403c',keeper='ffd631',apple='ce3321',
                  hoop='39312b',stave='a56339',mat='e2ac61',rope='fff2a5',king='d66a2d')
    path = OUT/'sagardotegi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.53,-1],[0,7,0],101,None),
             ('interior',[.47,.36,-1],[0,5,-12],30,(2,-16)),
             ('section',[0,0,-1],[0,11,0],77,(2,-12)),
             ('joinery',[.63,.38,-1],[-7,4.1,-12],5.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((abs(x)<12)&(z<0)&(y<17)&~np.isin(roles,["clay","ochre","rust"])) | ((roles=="board")&(z<0))
        if i==2:
            return z<-8
        if i==3:
            keep = (abs(x+7)<2)&(abs(z+12)<2)&np.isin(roles,['rung','axle','hub','butt','keeper'])
            tri[keep&(roles=='rung')&(z<-12)] += [0,0,-1.65]
            for sign in (-1,1):
                tri[keep&(roles=="keeper")&((y-5)*sign>0)] += [1.45,.29*sign,-.9]
            tri[keep&(roles=='axle')] += [0,0,-.65]
            return keep
        return np.ones(len(tri),bool)
    compare('sagardotegi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
