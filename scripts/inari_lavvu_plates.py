"""python -m scripts.inari_lavvu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inari_lavvu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='b2ceda',fork='de9c58',mitre='a94a24',dog='ffbd27',pole='995932',deck='de9957',
                  bone='fff3d8',hide='eab879',flax='f6d7a5',scarlet='c62721',gold='ffb915',blue='16448b',
                  green='367e57',lamp='ffcb42',coal='ff5112',hearth='534441',welt='c79152')
    name = 'inari_lavvu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'coal':[1,.1,0],'lamp':[1,.6,.1]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.18,.55,-1],[0,18,0],183,None),
             ('interior',[.42,.69,-1],[0,10,6],57,(2,-6)),
             ('section',[0,0,-1],[0,32,0],80,(2,0)),
             ('joinery',[.54,.63,1],[0,43,1],25,None)]
    x,y,z = tri.mean(1).T.copy()
    central = np.hypot(x,z)<37
    def filters(i):
        if i==3:
            tri[r=='mitre',:,1] += 4
            keys = r=='dog'
            angle = np.rint(np.arctan2(x[keys],z[keys])*1.5/np.pi)*2*np.pi/3
            tri[keys,:,0] += 4*np.sin(angle[:,None])
            tri[keys,:,2] += 4*np.cos(angle[:,None])
            return central&np.isin(r,['fork','dog','mitre'])
        if i==2:
            return central
        if i==1:
            return central|(r=='snow')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
