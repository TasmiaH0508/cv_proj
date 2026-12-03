import cv2

import numpy as np

import matplotlib.pyplot as plt

def generate_warped_images_of_patch(patch, seed=101):
    '''
    Takes in the patch that has not been transformed by preprocessing pipeline. 

    Returns list of transformed patches. 

    `patch` is expected to be RGB, but can be grayscale as well. 
    '''
    rng = np.random.default_rng(seed)

    height, width = patch.shape[:2]
    center = (width / 2, height / 2)

    warped_patches = []

    def apply_affine(matrix):
        warped = cv2.warpAffine(
            patch,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101
        )
        warped_patches.append(warped)

    # Original patch
    warped_patches.append(patch.copy())

    # Small rotations
    for angle in [-10, -5, 5, 10]:
        matrix = cv2.getRotationMatrix2D(
            center=center,
            angle=angle,
            scale=1.0
        )
        apply_affine(matrix)

    # Small translations
    max_dx = 0.10 * width
    max_dy = 0.10 * height

    for _ in range(8):
        dx = rng.uniform(-max_dx, max_dx)
        dy = rng.uniform(-max_dy, max_dy)

        matrix = np.array([
            [1.0, 0.0, dx],
            [0.0, 1.0, dy]
        ], dtype=np.float32)

        apply_affine(matrix)

    # Slight scaling
    for scale in [0.90, 0.95, 1.05, 1.10]:
        matrix = cv2.getRotationMatrix2D(
            center=center,
            angle=0.0,
            scale=scale
        )
        apply_affine(matrix)

    # Combined rotation, scaling, and translation
    for _ in range(12):
        angle = rng.uniform(-10, 10)
        scale = rng.uniform(0.90, 1.10)
        dx = rng.uniform(-0.08 * width, 0.08 * width)
        dy = rng.uniform(-0.08 * height, 0.08 * height)

        matrix = cv2.getRotationMatrix2D(
            center=center,
            angle=angle,
            scale=scale
        )

        matrix[0, 2] += dx
        matrix[1, 2] += dy

        apply_affine(matrix)

    # Mild affine transformations
    for _ in range(8):
        source_points = np.float32([
            [0, 0],
            [width - 1, 0],
            [0, height - 1]
        ])

        max_shift_x = 0.05 * width
        max_shift_y = 0.05 * height

        destination_points = source_points + rng.uniform(
            low=[-max_shift_x, -max_shift_y],
            high=[max_shift_x, max_shift_y],
            size=(3, 2)
        )

        matrix = cv2.getAffineTransform(
            source_points,
            destination_points.astype(np.float32)
        )

        apply_affine(matrix)

    return warped_patches

def create_target_response(patch, sigma, show_kernel=True):
    '''
    `patch` is the template being used, after it has been warped and transformed by the pipeline. 

    It is expected to have the shape (height, width). 
    '''
    img_height, img_width = patch.shape

    ax = np.linspace(-(img_width - 1) / 2., (img_width - 1) / 2., img_width)
    ay = np.linspace(-(img_height - 1) / 2., (img_height - 1) / 2., img_height)
    xx, yy = np.meshgrid(ax, ay)

    kernel = np.exp(-0.5 * (np.square(yy) + np.square(xx)) / np.square(sigma))
    kernel /= kernel.sum()

    if show_kernel:
        show_target_response(kernel)

    return kernel

def show_target_response(gaussian_response):
    '''
    To display target response. 
    '''
    plt.imshow(gaussian_response, cmap='RdBu')

def get_initial_MOSSE_filter():
    raise NotImplementedError