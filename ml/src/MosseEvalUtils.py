import matplotlib.pyplot as plt

import numpy as np

def trace_path(list_coordinates, reference_frame=None):
    rows, cols = reference_frame.shape[:2]
    img = np.zeros((rows, cols))
    for coordinate in list_coordinates:
        x, y = coordinate
        left_x = max(0, x - 3)
        right_x = min(cols, x + 3)

        top_y = max(0, y - 3)
        bottom_y = min(rows, y + 3)

        img[top_y:bottom_y, left_x:right_x] = 1

    plt.imshow(img, cmap='gray')