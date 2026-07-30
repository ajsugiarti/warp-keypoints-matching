The puppet warping is a rigid deformation technique which is based on Delaunay triangulation. To use this deformation, some point within the triangular mesh have to be picked as "control points" and new positions of these control points in the later-to-be-transformed image must be provided. Hence, the new positions act as anchors for the deformation. 
On the other hand, keypoints matching has been used to provide homography transformation matrix for aligning images of the same object taken from different point of view.

The idea in this work is a combination between puppet warping and keypoints matching. To align images of object from different POV, puppet warping is used to warp the object instead of homography. The control points and their corresponding shift or new positions needed by the puppet warping are provided by the keypoints matching.

Image Matching Web UI, which contains compilation of several models for keypoint matching is used in this work. 

# Acknowledgement
Part of this code is based on [Image Matching web UI](https://github.com/Vincentqyw/image-matching-webui/tree/main). This work also uses the [puppet-warp](https://github.com/mikecokina/puppet-warp) package.