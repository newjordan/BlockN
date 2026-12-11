"""Fit a model camera to hand-picked landmarks in the 960 x 731 Commons SW view.

The residuals are a silhouette diagnostic, not survey measurements. No photo
pixels enter the rendered image. Coordinates are the exported Y-up GLB frame.
"""
import numpy as np
from scipy.optimize import least_squares

LANDMARKS = [
    ('northern finial',(-49.8,90,-14.8),(238,69)),
    ('southern finial',(-43,71,7.1),(319,169)),
    ('rectangular lookout finial',(37,62.8,-13.4),(662,241)),
    ('west gable ridge',(-68.2,59.3,.72),(159,242)),
    ('court gable ridge',(-12,58.2,-3.1),(457,254)),
    ('west gable south eave',(-66.3,45,12.22),(186,332)),
    ('court gable south eave',(-12,45.8,5.4),(479,328)),
    ('lookout parapet centre',(37,46.6,-13.4),(661,317)),
    ('southern stair eave',(-43,58.6,7.1),(318,252)),
]

def fit():
    world=np.array([p for _,p,_ in LANDMARKS]); pixels=np.array([p for _,_,p in LANDMARKS]); target=np.array([-7.,36.,0.])
    def project(args):
        az,el,dist,focal,cx,cy=args
        ray=np.array([np.sin(az)*np.cos(el),np.sin(el),np.cos(az)*np.cos(el)])
        right=np.cross([0,1,0],ray); right/=np.linalg.norm(right); up=np.cross(ray,right)
        view=world-target;depth=dist-view@ray
        return np.stack([cx+focal*(view@right)/depth,cy-focal*(view@up)/depth],axis=-1)
    result=least_squares(lambda x:(project(x)-pixels).ravel(),[-.46,.12,260,1450,474,360],
        bounds=([-.9,-.25,135,1370,330,220],[0,.45,750,1560,610,510]),loss='soft_l1',f_scale=4)
    return result.x, project(result.x)-pixels

if __name__=='__main__':
    pose,err=fit();print('az / el / distance / focal length px / principal point:',pose)
    for (name,*_),e in zip(LANDMARKS,err):print(f'{name:30s} {np.linalg.norm(e):5.1f} px')
