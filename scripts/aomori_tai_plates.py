"""python -m scripts.aomori_tai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_tai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='ed3924',jade='139a84',azure='2278cd',gold='ffbf30',ink='222235',
                  cream='fff3cb',bamboo='be7633',fin='ee7128',rail='a62618',float='37475c',
                  baulk='e38a32',runner='923416',pivot='332429',leaf='d49a49',heel='edac52',
                  standard='ad5827',lug='ba3822',lock='f43213',mast='bb5c29',rib='ffbc41')
    path = OUT/'aomori_tai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.64,.82,-1],[5,10,16],188,None),
             ('interior',[-.62,.54,-1],[-2,13,0],39,None),
             ('section',[1,0,0],[-3,11,0],34,None),
             ('joinery',[.64,.45,-1],[-3,2,0],7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<26)&(abs(z)<11)&((z>=0)|(abs(z)<.4)|(y<1.5)|np.isin(roles,['bamboo','rib','mast','heel']))
        if i==2:
            return (abs(z)<11)&(tri[:,:,0].min(1)<-2.25)&(tri[:,:,0].max(1)>-3.75)
        if i==3:
            keep = (abs(x+3)<2)&(abs(z)<2)&np.isin(roles,['pivot','lug','foot','standard','lock','heel','leaf'])
            tri[keep&(roles=='standard'),:,2] += np.sign(z[keep&(roles=='standard')])[:,None]*.69
            tri[keep&(roles=='lock')] -= [0,0,1.44]
            tri[keep&np.isin(roles,['leaf','heel'])] += [0,.61,0]
            return keep
        return np.ones(len(x),bool)
    compare('aomori_tai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
