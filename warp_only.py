# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 14:01:21 2026

@author: annisa.sugiarti

Used to do puppet warp with previously saved prediction of matched keypoints.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from scipy.spatial import Delaunay
from pwarp.core import dtype
from pwarp import graph_defined_warp, graph_warp
from pwarp.core.precompute import arap_precompute

from run import remove_edge_kp

_FILE_LIST_F = '../file_list.csv'



# dictionary keys to extract keypoints
KPTS0_KEY = "keypoints0_orig"
KPTS1_KEY = "keypoints1_orig"
MMKPTS0_KEY = "mmkeypoints0_orig"
MMKPTS1_KEY = "mmkeypoints1_orig"
CONFID_KEY = "mmconf"

# use RANSAC confidence level to select control points
CONFIDENCE_LEVEL = 0.3

_MATCHERS = ['disk+lightglue',
             'LoMa-B',
             'LoMa-R',
             'raco+lightglue',
             'rdd(sparse)',
             'ripe(+mnn)',
             'sift']

def warp_matched(input_image0, # reference
               input_image1, # to be warped
               pred,
               ):
    """

    Parameters
    ----------
    input_image0 : Numpy array of image (H,W,C). Reference for keypoints matching.           
    input_image1 : Numpy array of image (H,W,C). To be warped according to input_image0.
    pred : Dictionary.
        Prediction from the keypoints matching model.

    
    Returns
    -------
    image_t : Numpy array of image (H,W,C). input_image1 which has been puppet-warped.
    """
    
    h,w,_ = input_image0.shape
          
    mkpts0 = pred[KPTS0_KEY]  # extracted keypoints from image0 --> reference for new position
    mkpts1 = pred[KPTS1_KEY]  # exracted keypoints from image1 --> would be transformed
    mmkpts0 = pred[MMKPTS0_KEY] # matched keypoints from im0
    mmkpts1 = pred[MMKPTS1_KEY] # matched keypoints from im1    
    confid = pred[CONFID_KEY]   #confidence level of each pair of matched keypoints
    
    # remove keypoints at the edge of image to prevent error in image warping
    # such keypoints 
    mkpts0 = remove_edge_kp(mkpts0,(h,w))
    mkpts1 = remove_edge_kp(mkpts1,(h,w))
    
    # create triangular mesh for image0 --> for reference
    tri0 = Delaunay(mkpts0)
    #retrieve vertice and faces
    r0 = tri0.points.astype(dtype.INT32)
    f0 = tri0.simplices.astype(dtype.INT32)

    # create triangular mesh for image1 --> would be transformed 
    tri1 = Delaunay(mkpts1)
    #retrieve vertice and faces
    r1 = tri1.points.astype(dtype.INT32)
    f1 = tri1.simplices.astype(dtype.INT32)
    
    # Precompute ARAP for image 1
    pre = arap_precompute(vertices=r1, faces=f1)
    
    # Extract control points
    control_pts_temp = np.array(np.where(confid>CONFIDENCE_LEVEL)).squeeze() # extract ids of keypoints with high confid
    
    mmmkpts1 = mmkpts1[control_pts_temp]  # matched keypoints with high RANSAC confid
    mmmkpts0 = mmkpts0[control_pts_temp]
    idx = []
    shift_temp = []
    try:
        for i in range(len(mkpts1)): #raw
            for j in range(len(mmmkpts1)): #ransac matched high confid
                if (mkpts1[i,:] == mmmkpts1[j,:]).all():
                    idx.append(i)
                    shift_temp.append(mmmkpts0[j,:])
    except:
        ctrl_num = control_pts_temp.size
        raise ValueError(f'Number of extracted control points: {ctrl_num}. Check confidence level.')

    control_pts = np.array(idx)  
    shift = np.array(shift_temp)
    
    # warp triangulation mesh of image1
    new_r1 = graph_warp(
        vertices=r1,
        faces=f1,
        control_indices=control_pts,
        shifted_locations=shift,
        precomputed=pre,
    )
    
    # warp image0 using the warped triangulation mesh
    image_t = graph_defined_warp(
        input_image1,
        vertices_src=r1,
        faces_src=f1,
        vertices_dst=new_r1,
        faces_dst=f1,
        bg_fill=0,
    )
    
    return image_t


def warp_image_list(file_info: pd.Series,
               matcher='disk+lightglue'):
    # Extract file location and save directory
    load_dir = file_info['load_dir']
    d_image0 = file_info['d_image0']
    f_image0 = file_info['f_image0']
    d_image1 = file_info['d_image1']
    f_image1 = file_info['f_image1']
    savedir = file_info['savedir'].format(matcher)
    
    savedir = os.path.join(savedir,d_image1)
    
    savename = os.path.splitext(f_image1)[0]
    
    if not os.path.isdir(savedir):
        os.makedirs(savedir)
    
    # Load images
    p_image0 = os.path.join(load_dir,d_image0,f_image0)
    p_image1 = os.path.join(load_dir,d_image1,f_image1)  
     
    input_image0 = cv2.cvtColor(cv2.imread(p_image0), cv2.COLOR_BGR2RGB)
    input_image1 = cv2.cvtColor(cv2.imread(p_image1), cv2.COLOR_BGR2RGB)
    
    # Load keypoints
    p_keypred = os.path.join(savedir,'{}_match_pred.npz'.format(savename))
    key_pred = np.load(p_keypred)
    
    puppetw_image = warp_matched(input_image0,input_image1,key_pred)
        
        
    # save puppet-warped image
    cv2.imwrite(os.path.join(savedir,'{}_puppet.png'.format(savename)), cv2.cvtColor(puppetw_image, cv2.COLOR_RGB2BGR))
    
def main():
    """
    Have been used for the following matchers:
         - disk+lightglue
         - ripe(+mnn)
         - rdd(sparse)  
         - raco+lightglue
         - LoMa-R --> pick this out of the LoMa family because it handles rotation.
         - LoMa-B --> compare with LoMa-R, use the Basic ver because the image resolution is small.
         - sift
    Other matchers --> imcui_cfg.yaml
    """
    df = pd.read_csv(_FILE_LIST_F, keep_default_na=False)
    length = df.shape[0]
    
    for _MATCHER in _MATCHERS:
        for i in range(length):
            ser = df.loc[i]
            warp_image_list(ser,_MATCHER)
    return

def test_one():
    """
    A test only for one line from the excel file list and one matcher to make sure the code is running.
    Also useful for inference of only one images pair.

    """
    
    df = pd.read_csv(_FILE_LIST_F)
    _MATCHER = _MATCHERS[0]
    ser = df.loc[0]
    warp_image_list(ser,_MATCHER)
    return
    
if __name__ == '__main__':
    main()
