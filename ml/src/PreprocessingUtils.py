import cv2

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def get_image_from_path(path_to_image):
    '''
    Returns RGB image. Has shape (H, W, C)
    '''
    img = cv2.imread(path_to_image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def convert_image_to_grayscale(image, colour_weights):
    raise NotImplementedError

def show_image_with_window(image, x:int=None, y:int=None, window_width:int=100, window_height:int=100, show_window=False):
    is_valid_coordinate = (x is not None) and (y is not None)
    if show_window and not is_valid_coordinate:
        raise ValueError('x and y must be integers if window is to be shown. ')

    plt.imshow(image)

    if show_window:
        left = x - window_width / 2
        bottom = y - window_height / 2
        box = Rectangle(
            (left, bottom),
            window_width,
            window_height,
            fill=False,
            edgecolor='red',
            linewidth=0.5,
        )
        plt.gca().add_patch(box)

    plt.axis('off')
    plt.show()
