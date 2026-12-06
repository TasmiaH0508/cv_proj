import cv2

import numpy as np

import matplotlib.pyplot as plt

'''
x for column and y for row. 
'''

def get_image_from_path(path_to_image):
    '''
    Returns RGB image. Has shape (H, W, C). The range is [0, 255]. 
    '''
    img = cv2.imread(path_to_image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def convert_to_grayscale(img, weights=(0.299, 0.587, 0.114)):
    '''
    `image` is a 3D np array. Is converted to 2D array representing grayscale image. The range is [0, 255]. 
    '''
    red_channel = img[:, :, 0]
    green_channel = img[:, :, 1]
    blue_channel = img[:, :, 2]

    img_gray = weights[0] * red_channel + weights[1] * green_channel + weights[2] * blue_channel
    img_gray = img_gray.astype(np.uint8)
    
    return img_gray

def extract_template(img, x, y, width, height, display_template=True):
    """
    Extracts a fixed-size template centered at (x, y).

    If the requested region extends beyond the image, the missing area is filled with black padding.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    img_height, img_width = img.shape[:2]
    is_grayscale = img.ndim == 2

    left_x = int(round(x - width / 2))
    top_y = int(round(y - height / 2))

    right_x = left_x + width
    bottom_y = top_y + height

    src_left = max(0, left_x)
    src_top = max(0, top_y)
    src_right = min(img_width, right_x)
    src_bottom = min(img_height, bottom_y)

    if is_grayscale:
        chosen_template = np.zeros(
            (height, width),
            dtype=img.dtype
        )
    else:
        channels = img.shape[2]
        chosen_template = np.zeros(
            (height, width, channels),
            dtype=img.dtype
        )

    dst_left = src_left - left_x
    dst_top = src_top - top_y
    dst_right = dst_left + (src_right - src_left)
    dst_bottom = dst_top + (src_bottom - src_top)

    if src_right > src_left and src_bottom > src_top:
        chosen_template[dst_top:dst_bottom, dst_left:dst_right] = (
            img[src_top:src_bottom, src_left:src_right]
        )

    if display_template:
        show_image(
            chosen_template,
            is_grayscale=is_grayscale
        )

    return chosen_template

def apply_logarithmic_transform(grayscale_img):
    '''
    `grayscale_img` is of shape (H, W), after the original coloured image has been transformed. 
    '''  
    rows = grayscale_img.shape[0]
    cols =  grayscale_img.shape[1]
    offset = np.ones((rows, cols)) * 1e-5
    transformed_img = np.log(grayscale_img + offset)
    return transformed_img

def normalise_intensity_values(img):
    '''
    Normalise the img after logarithmic transform. 
    '''
    img_mean = np.mean(img)
    img_std = np.std(img)
    normalised_img = (img - img_mean) / (img_std + 1e-5)
    return normalised_img

def apply_hann_window_to_image(img):
    '''
    Last stage of preprocessing, after normlisation. 
    '''
    height, width = img.shape
    w_y = np.hanning(height)
    w_x = np.hanning(width)
    window_2d = np.outer(w_y, w_x)
    res = window_2d * img
    return res

def apply_preprocessing_pipeline_to_image(img):
    '''
    Takes img/template and passes through pipeline
    '''
    grayscale_img = convert_to_grayscale(img)
    log_transform = apply_logarithmic_transform(grayscale_img)
    norm_img = normalise_intensity_values(log_transform)
    hann_window_res = apply_hann_window_to_image(norm_img)
    return hann_window_res

def show_image(img, is_grayscale=True):
    if is_grayscale:
        plt.imshow(img, cmap='gray', vmin=0, vmax=255)
    else:
        plt.imshow(img)

    plt.axis('off')
    plt.show()
