This dataset is part of a journal paper titled "Validation Pipeline for Deep Learning Inpainting of Specular Reflections in Endoscopic Imaging". The paper is currently under review.

The puppet warping is a rigid deformation technique which is based on Delaunay triangulation. To use this deformation, some point within the triangular mesh have to be picked as "control points" and new positions of these control points in the later-to-be-transformed image must be provided. Hence, the new positions act as anchors for the deformation. 
On the other hand, keypoints matching has been used to provide homography transformation matrix for aligning images of the same object taken from different point of view.

The idea in this work is a combination between puppet warping and keypoints matching. To align images of object from different POV, puppet warping is used to warp the object instead of homography. The control points and their corresponding shift or new positions needed by the puppet warping are provided by the keypoints matching.

Image Matching Web UI, which contains compilation of several models for keypoint matching is used in this work. 

# Requirements
This code is based on [Image Matching web UI](https://github.com/Vincentqyw/image-matching-webui/tree/main) and [puppet-warp](https://github.com/mikecokina/puppet-warp) package.

1. Install `imcui` with pip. From Image matching web UI docs:
```
pip install imcui
```
2. Install the latest version of `puppet-warp (version 0.4.dev0)` from git. From puppet-warp docs:
```
pip install git+https://github.com/mikecokina/puppet-warp.git@dev
```


# Usage
The code `run.py` was written to wrap a set of image pairs from a CSV file. 
The image pairs are `image0` which will be the reference image, and `image1` which will be warped to match `image0`. Example of the CSV file and the image pairs are in folder [example](example).

The CSV file should contain the following columns to work:
| Column | Description |
| --- | --- |
| load_dir | Parent of the image folder. |
| d_image0 | The image folder of image `image0`. This image will be the reference for warping. |
| f_image0 | Filename of image `image0`. |
| d_image1 | The image folder of image `image1`. This image will be warped. |
| f_image1 | Filename of image `image1`. |
| savedir | Location to save warped `image1`. |

Optional columns used for visualization in the journal paper.
| Column | Description |
| --- | --- |
| bbox_* | Bounding box containing features in `image0`. |
| bbox_*2 | Bounding box containing features in `image1`. |

*(xmin, ymin, w, h)

## Demo using example
Run the following

```
python -m run --run_mode all --matcher disk+lightglue
```

The `run.py` is still loosely using the return objects from the function `run_matching` from IMCUI, which includes model initialization. Hence, the matcher model is initialized and the weight is loaded everytime the script matchs a pair of images, which is ineffective.
In the future, to make the run more efficient, a new function which is based on `run_matching` with the puppet-warping included within should be written.


# Acknowledgement
This code is based on [Image Matching web UI](https://github.com/Vincentqyw/image-matching-webui/tree/main). This work also uses the [puppet-warp](https://github.com/mikecokina/puppet-warp) package.
Images in the example in this repo are from [GLENDA dataset](https://dl.acm.org/doi/abs/10.1007/978-3-030-37734-2_36).