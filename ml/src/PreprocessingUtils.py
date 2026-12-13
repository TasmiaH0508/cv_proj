import cv2
import numpy as np
import matplotlib.pyplot as plt

'''
x for column and y for row.
'''

def get_image_from_path(path_to_image):
    '''
    Returns RGB image, shape (H, W, C), range [0, 255].
    '''
    img = cv2.imread(path_to_image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def convert_to_grayscale(img, weights=(0.299, 0.587, 0.114)):
    '''
    3D RGB array -> 2D uint8 grayscale array in [0, 255]. 2D input is returned unchanged.
    '''
    if img.ndim == 2:
        return img
    img_gray = weights[0] * img[:, :, 0] + weights[1] * img[:, :, 1] + weights[2] * img[:, :, 2]
    return img_gray.astype(np.uint8)

def extract_template(img, x, y, width, height, display_template=False):
    """
    Extracts a fixed-size patch centred at (x, y) from a grayscale image.
    Returns (patch, mask). mask == 1 where padding was applied.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    img_height, img_width = img.shape

    left_x = int(round(x - width / 2))
    top_y = int(round(y - height / 2))
    right_x = left_x + width
    bottom_y = top_y + height

    src_left, src_top = max(0, left_x), max(0, top_y)
    src_right, src_bottom = min(img_width, right_x), min(img_height, bottom_y)

    chosen_template = np.zeros((height, width), dtype=img.dtype)
    mask = np.ones((height, width), dtype=np.uint8)

    dst_left = src_left - left_x
    dst_top = src_top - top_y
    dst_right = dst_left + (src_right - src_left)
    dst_bottom = dst_top + (src_bottom - src_top)

    if src_right > src_left and src_bottom > src_top:
        chosen_template[dst_top:dst_bottom, dst_left:dst_right] = img[src_top:src_bottom, src_left:src_right]
        mask[dst_top:dst_bottom, dst_left:dst_right] = 0

    if display_template:
        show_image(chosen_template, is_grayscale=True)

    return chosen_template, mask

def apply_logarithmic_transform(grayscale_img, mask):
    '''
    Returns a NEW float64 array. (The old version wrote log values back into a
    uint8 array, which truncated/wrapped them and destroyed the image.)
    '''
    out = np.zeros(grayscale_img.shape, dtype=np.float64)
    valid = mask == 0
    out[valid] = np.log(grayscale_img[valid].astype(np.float64) + 1.0)
    return out

def normalise_intensity_values(img, mask):
    '''
    Zero-mean / unit-std over the non-padded pixels. Padding stays 0.
    '''
    out = np.zeros_like(img, dtype=np.float64)
    valid = mask == 0
    if valid.any():
        vals = img[valid]
        out[valid] = (vals - vals.mean()) / (vals.std() + 1e-5)
    return out

def apply_hann_window_to_image(img):
    height, width = img.shape
    window_2d = np.outer(np.hanning(height), np.hanning(width))
    return window_2d * img

def apply_preprocessing_pipeline_to_image(img, mask):
    '''
    log -> normalise -> hann window. Returns float64.
    '''
    log_transform = apply_logarithmic_transform(img, mask)
    norm_img = normalise_intensity_values(log_transform, mask)
    return apply_hann_window_to_image(norm_img)

def show_image(img, is_grayscale=True):
    if is_grayscale:
        plt.imshow(img, cmap='gray', vmin=0, vmax=255)
    else:
        plt.imshow(img)
    plt.axis('off')
    plt.show()