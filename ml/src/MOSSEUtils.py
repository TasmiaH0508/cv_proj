import cv2

import numpy as np

from scipy.fft import fft2, ifft2

import matplotlib.pyplot as plt

import PreprocessingUtils as pu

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
    max_dx = 0.01 * width
    max_dy = 0.01 * height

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
        scale = rng.uniform(0.95, 1.05)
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

def get_initial_MOSSE_filter(list_warped_img:list, target_response):
    '''
    Uses warped transformations of img. 
    '''
    height, width = list_warped_img[0].shape

    X = np.empty(
        (len(list_warped_img), height, width),
        dtype=np.complex128
    )
    for i in range(len(list_warped_img)):
        fourier_applied_to_warped_img = fft2(list_warped_img[i])
        X[i, :, :] = fourier_applied_to_warped_img

    X_conj = np.conj(X)

    fourier_transformed_response = fft2(target_response)

    A = np.sum(X_conj * fourier_transformed_response, axis=0)
    B = np.sum(X_conj * X, axis=0)

    initial_mosse_filter = A / (B + 1e-5)
    return initial_mosse_filter

def extract_and_preprocess_search_region(next_img_frame, curr_x, curr_y, search_region_width, search_range_height, display_region=True):
    '''
    Returns the search region as a numpy array. Correlation can be applied using a template after relevant preprocessing. 

    `next_img_frame` is the raw img. 
    '''
    extracted_search_region = pu.extract_template(next_img_frame, curr_x, curr_y, search_region_width, search_range_height, display_template=display_region)
    preprocessed_search_region = pu.apply_preprocessing_pipeline_to_image(extracted_search_region)
    return preprocessed_search_region

def perform_cross_correlation(search_region, filter):
    '''
    Performs cross correlation using matrix operations so that operations are faster. 
    '''
    search_region_rows, search_region_cols = search_region.shape
    filter_height, filter_width = filter.shape
    num_windows_horizontal = search_region_cols - filter_width + 1
    num_windows_vertical = search_region_rows - filter_height + 1
    num_windows = num_windows_vertical * num_windows_horizontal
    search_matrix = np.empty((num_windows, filter_height * filter_width), dtype=np.complex128)

    for i in range(num_windows_vertical):
        for j in range(num_windows_horizontal):
            window = search_region[i:i+filter_height, j:j+filter_width]
            window_index = i * num_windows_vertical + j
            search_matrix[window_index, :] = window.flatten()

    filter_vector = np.reshape(filter.flatten(), (filter_height * filter_width, 1))
    correlation_res = search_matrix @ filter_vector
    correlation_res = np.reshape(correlation_res, (num_windows_vertical, num_windows_horizontal))
    return correlation_res

def get_next_location(extracted_search_region, mosse_filter, display_response=True):
    fourier_transform_for_search_region = fft2(extracted_search_region)
    cross_correlation_with_mosse_filter = perform_cross_correlation(fourier_transform_for_search_region, mosse_filter)

    response = ifft2(cross_correlation_with_mosse_filter).real
    if display_response:
        pu.show_image(response, is_grayscale=False)

    # return the coordinates of the new peak or the displacement

    # may need to return fourier_transform_for_search_region

def update_mosse_filter(initial_mosse_filter, fourier_transform_for_search_region, learning_rate, A, B):
    raise NotImplementedError