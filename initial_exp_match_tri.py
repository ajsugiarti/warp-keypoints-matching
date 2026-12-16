# -*- coding: utf-8 -*-
"""
Created on Wed May  6 15:06:12 2026

@author: annisa.sugiarti

This code is initial test of running keypoints matching and puppet warping.

The puppet warping is a rigid deformation technique which is based on Delaunay 
triangulation. To use this deformation, some point within the triangular mesh
have to be picked as "control points" and new positions of these control points 
in the later-to-be-transformed image must be provided. Hence, the new positions 
act as anchors for the deformation.
The idea in this work is to use keypoints matching to provide the control points.

For the keypoints matching, this code uses run_matching from imcui.ui.utils 
which has been modified by removing the "yield" funtion. This is to prevent 
the run_matching funciton becoming a function generator, which is useful for the 
original IMCUI UI but not in our application.

The configuration file "imcui_cfg.yaml" is taken from imcui.config, see app.yaml
in env\Lib\site-packages\imcui\config

image0 --> serve as reference, to provide control points with new position
            information for the rigid deformation (the puppet warping).
image1 --> to be transformed to match image0.

The run_matching function provide three type of keypoints for the input image pair.
- keypoints0_orig: The detected feature on each image before matching.
                    Keypoints from each image even their indices within 
                    the array are not yet related.
- mkeypoints0_orig: Keypoints which have been matched. In this case, the indices
                    of keypoints from image1, i.e. mkeypoints1_orig, have been 
                    rearranged to match mkeypoints0_orig, such that match 
                    keypoints from each image have the same indices.
- mmkeypoints0_orig: Matched keypoints with RANSAC confidence level higher than 
                    threshold.
                    
Three modes are being tested using "tag".

1. tag == "KPTS_RANSAC"
Matched keypoints with RANSAC confidence level higher than threshold are used 
to create triangular mesh for each image. These keypoints from image0 are also 
used as control points to warp image1.

2. tag == "KPTS_RAW"
All matched keypoints, regardless of the RANSAC confidence level are used to 
create triangular mesh for each image. These keypoints from image0 are also used 
as control points to warp image1.

3. tag == "ORI"
All extracted keypoints of each image, regardless of being matched or not, are 
used to create triangulation for each image. However, only the matched keypoints 
from image0 with RANSAC confidence level higher than threshold are being used as
control points to warp image1. In this case, we must be careful as indices of the
keypoints in keypoints0_orig and keypoints1_orig do not match.
Hence, extra care must be put when extracting indices and new positions of the 
control points from mmkeypoints0_orig and determining which points within 
keypoints1_orig are the control points.

"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.spatial import Delaunay
from imcui.ui.utils import get_matcher_zoo, load_config
from pwarp.core import dtype
from pwarp import graph_defined_warp, graph_warp
from pwarp.core.precompute import arap_precompute

from run_match_imcui import run_matching

# Define experiment mode
tag = "ORI"
if tag == "KPTS_RAW":
    KPTS0_KEY = "mkeypoints0_orig"
    KPTS1_KEY = "mkeypoints1_orig"
    CONFID_KEY = "mconf"
elif tag == "KPTS_RANSAC":
    KPTS0_KEY = "mmkeypoints0_orig"
    KPTS1_KEY = "mmkeypoints1_orig"
    CONFID_KEY = "mmconf"
elif tag == "ORI":
    KPTS0_KEY = "keypoints0_orig"
    KPTS1_KEY = "keypoints1_orig"
    MMKPTS0_KEY = "mmkeypoints0_orig"
    MMKPTS1_KEY = "mmkeypoints1_orig"
    CONFID_KEY = "mmconf"
match_setting_threshold = 0.1
match_setting_max_keypoints = 1000
detect_keypoints_threshold = 0.015
matcher_list = "LoMa-B"

# load config for image matching to lookup matcher zoo
config_path = "imcui_cfg.yaml"
cfg = load_config(config_path)
matcher_zoo = get_matcher_zoo(cfg["matcher_zoo"])


# load images
load_dir = '../../../Data/GLENDA_selected/no_pathology/v_2507_s_2606-2755'

f_image0 = "f_2646.jpg" # reference image
f_image1 = "f_2727.jpg" # would be transformed to match image0

p_image0 = os.path.join(load_dir,f_image0)
p_image1 = os.path.join(load_dir,f_image1)  
 
input_image0 = cv2.cvtColor(cv2.imread(p_image0), cv2.COLOR_BGR2RGB)
input_image1 = cv2.cvtColor(cv2.imread(p_image1), cv2.COLOR_BGR2RGB)

# make save directory
savedir = '../puppet_warped/glenda/LoMa-B'
if not os.path.isdir(savedir):
    os.makedirs(savedir)

# Look for matching points using disk + lightglue
outputs = run_matching(input_image0, input_image1, match_setting_threshold, match_setting_max_keypoints, 
                       detect_keypoints_threshold, matcher_list,
                       matcher_zoo = matcher_zoo,
                       image_width = 320,
                       image_height = 320)


output_matches_ransac = outputs[2]
plt.figure(num=0)
plt.imshow(output_matches_ransac)
plt.axis('off')

output_wrapped = outputs[-4]
plt.figure(num=1)
plt.imshow(output_wrapped)
plt.axis('off')

pred = outputs[-3]
mkpts0 = pred[KPTS0_KEY]  #matched points from image0 --> reference for new position
mkpts1 = pred[KPTS1_KEY]  #matched points from image1 --> would be transformed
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

# Compare triangular mesh of both images
if tag == "ORI":
    mmkpts0 = pred[MMKPTS0_KEY] # RANSAC keypoints from im0
    mmkpts1 = pred[MMKPTS1_KEY] # RANSAC keypoints from im1
    
    plt.figure(num=2)
    
    plt.subplot(121)
    plt.imshow(input_image0)
    plt.triplot(mkpts0[:,0], mkpts0[:,1], tri0.simplices)
    plt.plot(mmkpts0[:,0], mmkpts0[:,1], '*')
    
    plt.subplot(122)
    plt.imshow(input_image1)
    plt.triplot(mkpts1[:,0], mkpts1[:,1], tri1.simplices)
    plt.plot(mmkpts1[:,0], mmkpts1[:,1], '*')
    plt.show()
    
else:
    plt.figure(num=2)
    
    plt.subplot(121)
    plt.imshow(input_image0)
    plt.triplot(mkpts0[:,0], mkpts0[:,1], tri0.simplices)
    plt.plot(mkpts0[:,0], mkpts0[:,1], '*')
    
    plt.subplot(122)
    plt.imshow(input_image1)
    plt.triplot(mkpts1[:,0], mkpts1[:,1], tri1.simplices)
    plt.plot(mkpts1[:,0], mkpts1[:,1], '*')
    plt.show()

# Precompute ARAP for image 1
pre = arap_precompute(vertices=r1, faces=f1)


# #use all points as control
# control_pts = np.arange(0,len(mkpts1),dtype=int)

#%%
# use RANSAC confidence level to select control points
CONFIDENCE_LEVEL = 0.4

if tag == "ORI":
    # === Initial attempt when new positions was extracted from image1 to warp image0 ===
    # control_pts_temp = np.array(np.where(confid>CONFIDENCE_LEVEL)).squeeze() # extract keypoints with high confid
    # mmkpts0 = pred[MMKPTS0_KEY] # RANSAC keypoints from im0
    # mmkpts1 = pred[MMKPTS1_KEY] # RANSAC keypoints from im1
    
    # mmmkpts0 = mmkpts0[control_pts_temp]
    # idx = []
    # for i in range(len(mkpts0)): #raw
    #     for j in range(len(mmmkpts0)): #ransac matched high confid
    #         if (mkpts0[i,:] == mmmkpts0[j,:]).all():
    #             idx.append(i)
    # control_pts = np.array(idx)  
    
    
    # shift = mmkpts1[control_pts_temp] # --> for new position from image 1


    # === Final attempt to match IMCUI warp convention ===================================
    # === New positions are extracted from image0 to warp image 1 ========================
    control_pts_temp = np.array(np.where(confid>CONFIDENCE_LEVEL)).squeeze() # extract ids of keypoints with high confid
    
    mmmkpts1 = mmkpts1[control_pts_temp]  #RANSAC keypoints with high confid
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
    
     
else:
    control_pts = np.array(np.where(confid>CONFIDENCE_LEVEL)).squeeze()
    shift = r0[control_pts] # --> for new position from image 0


# warp triangulation mesh of image1
new_r1 = graph_warp(
    vertices=r1,
    faces=f1,
    control_indices=control_pts,
    shifted_locations=shift,
    precomputed=pre,
)

fig,axs = plt.subplots(1,2,num=3)
axs[0].triplot(r1.T[0], r1.T[1], f1, lw=0.5)
axs[0].plot(r1[control_pts,0], r1[control_pts,1], '*')
axs[1].triplot(new_r1.T[0], new_r1.T[1], f1, lw=0.5)
axs[1].plot(new_r1[control_pts,0], new_r1[control_pts,1], '*')
axs[0].set_ylim(bottom=320,top=0)
axs[1].set_ylim(bottom=320,top=0)
axs[0].set_xlim(right=640,left=0)
axs[1].set_xlim(right=640,left=0)
axs[0].set_aspect('equal','box')
axs[1].set_aspect('equal','box')
axs[0].set_title('Mesh before warp')
axs[1].set_title('Mesh after warp')


# warp image0 using the warped triangulation mesh
image_t = graph_defined_warp(
    input_image1,
    vertices_src=r1,
    faces_src=f1,
    vertices_dst=new_r1,
    faces_dst=f1,
)



fig,ax = plt.subplots(1,3,num=4)
ax[2].imshow(input_image1)
ax[1].imshow(image_t)
ax[0].imshow(input_image0)

ax[2].set_title('Original image1')
ax[1].set_title('Transformed image1')
ax[0].set_title('Image0')

# cv2.imwrite(os.path.join(savedir,f_image1), cv2.cvtColor(image_t, cv2.COLOR_RGB2BGR))
# cv2.imwrite(os.path.join(savedir,os.path.splitext(f_image1)[0],'ransac.png'), cv2.cvtColor(output_matches_ransac, cv2.COLOR_RGB2BGR))
# cv2.imwrite(os.path.join(savedir,os.path.splitext(f_image1)[0],'homography.png'), cv2.cvtColor(output_wrapped, cv2.COLOR_RGB2BGR))
# cv2.imwrite(os.path.join(savedir,os.path.splitext(f_image1)[0],'raw.png'), cv2.cvtColor(outputs[0], cv2.COLOR_RGB2BGR))

pred['ctrl_pts'] = control_pts
pred['new_vertices'] = new_r1
# np.savez(os.path.join(savedir,os.path.splitext(f_image1)[0],'match_pred.npz'),**pred)

#%%
fig,ax = plt.subplots(3,3,num=5)
ax[0,1].imshow(input_image1)
ax[0,2].imshow(image_t)
ax[0,0].imshow(input_image0)

ax[0,1].set_title('Original\nvalidation frame')
ax[0,2].set_title('Warped\nvalidation frame')
ax[0,0].set_title('Test frame')

ax[1,2].axis('off')
ax[2,0].axis('off')

if tag == "ORI":
    ax[1,0].imshow(input_image0)
    # ax[1,0].triplot(mkpts0[:,0], mkpts0[:,1], tri0.simplices)
    ax[1,0].plot(mmkpts0[:,0], mmkpts0[:,1], '*',color='g')
    
    ax[1,1].imshow(input_image1)
    # ax[1,2].triplot(mkpts1[:,0], mkpts1[:,1], tri1.simplices)
    ax[1,1].plot(mmkpts1[:,0], mmkpts1[:,1], '*',color='g')
    
else:
    ax[1,0].imshow(input_image0)
    # ax[1,0].triplot(mkpts0[:,0], mkpts0[:,1], tri0.simplices)
    ax[1,0].plot(mkpts0[:,0], mkpts0[:,1], '*',color='g')
    
    ax[1,1].imshow(input_image1)
    # ax[1,2].triplot(mkpts1[:,0], mkpts1[:,1], tri1.simplices)
    ax[1,1].plot(mkpts1[:,0], mkpts1[:,1], '*',color='g')

ax[1,0].set_title('Matched keypoints')
ax[1,1].set_title('Matched keypoints')


ax[2,1].triplot(r1.T[0], r1.T[1], f1, lw=0.5)
ax[2,1].plot(r1[control_pts,0], r1[control_pts,1], '*')
ax[2,2].triplot(new_r1.T[0], new_r1.T[1], f1, lw=0.5)
ax[2,2].plot(new_r1[control_pts,0], new_r1[control_pts,1], '*')
ax[2,1].set_ylim(bottom=320,top=0)
ax[2,2].set_ylim(bottom=320,top=0)
ax[2,1].set_xlim(right=640,left=0)
ax[2,2].set_xlim(right=640,left=0)
ax[2,1].set_aspect('equal','box')
ax[2,2].set_aspect('equal','box')
ax[2,1].set_title('Mesh before warp')
ax[2,2].set_title('Mesh after warp')