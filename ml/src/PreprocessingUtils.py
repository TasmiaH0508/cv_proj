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

def extract_template_from_grayscale_image(grayscale_img, x, y, width, height, display_template=True):
    if len(grayscale_img.shape) != 2:
        raise ValueError('Ensure that the image is grayscale')

    img_height, img_width = grayscale_img.shape
    is_valid_coordinate = 0 <= x < img_height and 0 <= y < img_width
    if not is_valid_coordinate:
        raise ValueError('Coordinates not valid')
    
    left_x = max(0, int(x - width / 2))
    right_x = min(img_height, int(x + width / 2))
    top_y = max(0, int(y - height / 2))
    bottom_y = min(img_width, int(y + height / 2))

    chosen_template = grayscale_img[left_x:right_x, top_y:bottom_y]
    if display_template:
        show_image(chosen_template, is_grayscale=True)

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

def get_hann_window(img):
    height, width = img.shape
    w_y = np.hanning(height)
    w_x = np.hanning(width)
    window_2d = np.outer(w_y, w_x)
    return window_2d

def show_image(img, is_grayscale=False):
    if is_grayscale:
        plt.imshow(img, cmap='gray', vmin=0, vmax=255)
    else:
        plt.imshow(img)

    plt.axis('off')
    plt.show()
