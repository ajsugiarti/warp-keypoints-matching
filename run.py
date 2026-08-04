# -*- coding: utf-8 -*-
"""
Created on Wed Jul 29 11:51:43 2026

@author: annisa.sugiarti
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from scipy.spatial import Delaunay
from imcui.ui.utils import get_matcher_zoo, load_config
from pwarp.core import dtype
from pwarp import graph_defined_warp, graph_warp
from pwarp.core.precompute import arap_precompute

from run_match_imcui import run_matching

_FILE_LIST_F = '../file_list.csv'

# variables for run_matching
match_setting_threshold = 0.1
match_setting_max_keypoints = 1000
detect_keypoints_threshold = 0.015

# load config for image matching to lookup matcher zoo
config_path = "imcui_cfg.yaml"
cfg = load_config(config_path)
_matcher_zoo = get_matcher_zoo(cfg["matcher_zoo"])

# dictionary keys to extract keypoints
KPTS0_KEY = "keypoints0_orig"
KPTS1_KEY = "keypoints1_orig"
MMKPTS0_KEY = "mmkeypoints0_orig"
MMKPTS1_KEY = "mmkeypoints1_orig"
CONFID_KEY = "mmconf"

# use RANSAC confidence level to select control points
CONFIDENCE_LEVEL = 0.6

_MATCHER = 'raco+lightglue'
  
    
def match_warp(input_image0, # reference
               input_image1, # to be warped
               matcher='disk+lightglue',
               return_homography:bool=False):
    """

    Parameters
    ----------
    input_image0 : Numpy array of image (H,W,C). Reference for keypoints matching.           
    input_image1 : Numpy array of image (H,W,C). To be warped according to input_image0.
    matcher : str, optional
        Model used for keypoints matching. The default is 'disk+lightglue'. 
        See imcui_cfg.yaml for other available matchers.
    return_homography: bool. If true, also return the input_image1 which is warped
                        using homography by run_matching instead of puppet warp.
    
    Returns
    -------
    image_t : Numpy array of image (H,W,C). input_image1 which has been puppet-warped.
    pred : Predicted matched keypoints from run_matching with added control points and vertices.
    image_h : Numpy array of image (H,W,C). input_image1 which has been warped using homography.
                Only if return_homography = True
    """
    
    h,w,_ = input_image0.shape
        
    # Look for matching points 
    outputs = run_matching(input_image0, input_image1, match_setting_threshold, match_setting_max_keypoints, 
                           detect_keypoints_threshold, matcher,
                           matcher_zoo = _matcher_zoo,
                           image_width = 320,
                           image_height = 320)    
        
    pred = outputs[-3]
    mkpts0 = pred[KPTS0_KEY]  # extracted keypoints from image0 --> reference for new position
    mkpts1 = pred[KPTS1_KEY]  # exracted keypoints from image1 --> would be transformed
    mmkpts0 = pred[MMKPTS0_KEY] # matched keypoints from im0
    mmkpts1 = pred[MMKPTS1_KEY] # matched keypoints from im1    
    confid = pred[CONFID_KEY]   #confidence level of each pair of matched keypoints
    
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
    for i in range(len(mkpts1)): #raw
        for j in range(len(mmmkpts1)): #ransac matched high confid
            if (mkpts1[i,:] == mmmkpts1[j,:]).all():
                idx.append(i)
                shift_temp.append(mmmkpts0[j,:])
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
    )
    
    # save keypoints and filename of reference frame
    pred['ctrl_pts'] = control_pts
    pred['new_vertices'] = new_r1
    
    if return_homography:
        image_h = outputs[-1]
        return image_t, pred, image_h
    else:
        return image_t, pred

def match_image_list(file_info: pd.Series,
               matcher='disk+lightglue'):
    # Extract file location and save directory
    load_dir = file_info['load_dir']
    d_image0 = file_info['d_image0']
    f_image0 = file_info['f_image0']
    d_image1 = file_info['d_image1']
    f_image1 = file_info['f_image1']
    savedir = file_info['savedir'].format(matcher)
    
    savedir = os.path.join(savedir,d_image1)
    
    if not os.path.isdir(savedir):
        os.makedirs(savedir)
    
    # Load images
    p_image0 = os.path.join(load_dir,d_image0,f_image0)
    p_image1 = os.path.join(load_dir,d_image1,f_image1)  
     
    input_image0 = cv2.cvtColor(cv2.imread(p_image0), cv2.COLOR_BGR2RGB)
    input_image1 = cv2.cvtColor(cv2.imread(p_image1), cv2.COLOR_BGR2RGB)
    
    puppetw_image,match_pred,homow_image = match_warp(input_image0,input_image1,
                                                       matcher=matcher,
                                                       return_homography=True)
    
    savename = os.path.splitext(f_image1)[0]
        
    # save puppet-warped image
    cv2.imwrite(os.path.join(savedir,'{}_puppet.png'.format(savename)), cv2.cvtColor(puppetw_image, cv2.COLOR_RGB2BGR))
    
    # save image warped with homography
    cv2.imwrite(os.path.join(savedir,'{}_homography.png'.format(savename)), cv2.cvtColor(homow_image, cv2.COLOR_RGB2BGR))
    
    # save keypoints and filename of reference frame
    match_pred['reference_frame'] = os.path.join(d_image0,f_image0)
    np.savez(os.path.join(savedir,'{}_match_pred.npz'.format(savename)),**match_pred)


def main():
    """
    Have been used for the following matchers:
         - disk+lightglue
         - ripe(+mnn)
         - rdd(sparse)  
         - raco+lightglue
    Other matchers --> imcui_cfg.yaml
    """
    df = pd.read_csv(_FILE_LIST_F, keep_default_na=False)
    length = df.shape[0]
    
    
    for i in range(length):
        ser = df.loc[i]
        match_image_list(ser,_MATCHER)
    return

def smoke_test():
    """
    A test only for one line from the excel file list to make sure the code is running.

    """
    
    df = pd.read_csv(_FILE_LIST_F)

    ser = df.loc[17]
    match_image_list(ser,_MATCHER)
    return
    
if __name__ == '__main__':
    smoke_test()
