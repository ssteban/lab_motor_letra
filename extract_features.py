# extract_features.py
import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops
from sklearn.decomposition import PCA


def preprocess_image(img_path, size=(512, 512)):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    bw = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    kernel = np.ones((3, 3), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    bw = cv2.resize(bw, size)

    return bw


def extract_features(img_path):
    bw = preprocess_image(img_path)

    # Skeleton
    skel = skeletonize(bw > 0)
    skel = skel.astype(np.uint8)

    # Stroke width
    dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    stroke_widths = dist[skel == 1] * 2

    mean_stroke_width = np.mean(stroke_widths)
    std_stroke_width = np.std(stroke_widths)

    # Connected components
    labeled = label(skel)
    regions = regionprops(labeled)

    num_components = len(regions)
    lengths = [r.area for r in regions]

    total_length = np.sum(lengths)
    mean_component_length = np.mean(lengths) if lengths else 0
    continuity_ratio = total_length / max(num_components, 1)

    # Pixel density
    pixel_density = np.sum(bw > 0) / bw.size

    # Slant angle (PCA)
    coords = np.column_stack(np.where(skel > 0))
    if len(coords) > 10:
        pca = PCA(n_components=2).fit(coords)
        slant_angle = np.degrees(np.arctan2(
            pca.components_[0][0], pca.components_[0][1]
        ))
    else:
        slant_angle = 0

    # Curvature proxy
    curvature_variance = np.var(np.diff(coords, axis=0)) if len(coords) > 10 else 0

    # Size variability
    size_variability = np.std(lengths) / (np.mean(lengths) + 1e-5) if lengths else 0

    # Spacing variance
    spacing_variance = np.var(np.diff(coords[:, 1])) if len(coords) > 10 else 0

    # Tremor index (high freq changes)
    tremor_index = np.mean(np.abs(np.diff(coords, axis=0))) if len(coords) > 10 else 0

    return [
        mean_stroke_width,
        std_stroke_width,
        total_length,
        num_components,
        mean_component_length,
        continuity_ratio,
        pixel_density,
        slant_angle,
        size_variability,
        curvature_variance,
        spacing_variance,
        tremor_index
    ]
