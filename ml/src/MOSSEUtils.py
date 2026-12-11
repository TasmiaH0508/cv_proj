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

    Returns starting MOSSE template as well as `A` and `B`, which will be used for modifying the kernel later. 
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
    return initial_mosse_filter, A, B

def extract_and_preprocess_region(next_img_frame, curr_x, curr_y, search_region_width, search_range_height, display_region=True):
    '''
    Returns the search region as a numpy array. Correlation can be applied using a template after relevant preprocessing. 

    `next_img_frame` is the raw img. 
    '''
    grayscale_img = pu.convert_to_grayscale(next_img_frame)
    extracted_search_region, mask = pu.extract_template(grayscale_img, curr_x, curr_y, search_region_width, search_range_height, display_template=display_region)
    preprocessed_search_region = pu.apply_preprocessing_pipeline_to_image(extracted_search_region, mask)
    return preprocessed_search_region, mask

# do correctness test for this
def perform_cross_correlation_and_get_displacement(next_img_frame, curr_x, curr_y, search_region_width, search_region_height, filter):
    '''
    Takes the full 3 dimensional frame, extracts search region and preprocesses it. 
    Performs cross correlation using matrix operations so that operations are faster. 

    Returns correlation result and displacement from centre to peak coordinates. 
    '''
    # `search_region` is spatial data here.  The MOSSE filter is stored in
    # Fourier space, so convert it back before using OpenCV's efficient,
    # memory-bounded sliding correlation.  Building a matrix containing every
    # window can require tens of gigabytes for a 500x500 search region.
    search_region, mask = extract_and_preprocess_region(next_img_frame, curr_x, curr_y, search_region_width, search_region_height, display_region=False)
    search_region_rows, search_region_cols = search_region.shape
    filter_height, filter_width = filter.shape
    if filter_height > search_region_rows or filter_width > search_region_cols:
        raise ValueError("The search region must be at least as large as the filter")

    spatial_filter = np.fft.ifft2(filter).real.astype(np.float32)
    spatial_search = np.asarray(search_region, dtype=np.float32)
    correlation_res = cv2.matchTemplate(
        spatial_search,
        spatial_filter,
        cv2.TM_CCORR_NORMED,
    )

    padding_mask = mask.astype(np.uint8)
    template_area = np.ones(
        (filter_height, filter_width),
        dtype=np.uint8,
    )

    padding_counts = cv2.matchTemplate(
        padding_mask,
        template_area,
        cv2.TM_CCORR,
    )

    valid_locations = padding_counts == 0

    masked_correlation = correlation_res.copy()
    masked_correlation[~valid_locations] = -np.inf

    _, _, _, max_location = cv2.minMaxLoc(masked_correlation)
    
    peak_x, peak_y = max_location
    peak_window_centre = (
        peak_x + filter_width // 2,
        peak_y + filter_height // 2,
    )
    search_centre = (search_region_cols // 2, search_region_rows // 2)
    displacement = (
        peak_window_centre[0] - search_centre[0],
        peak_window_centre[1] - search_centre[1],
    )

    return correlation_res, displacement

def get_next_location(curr_x, curr_y, next_img_frame, search_region_width, search_region_height, mosse_filter, display_response=True):
    '''
    `curr_x` and `curr_y` is the position of the target in the previous frame. 

    `next_img_frame` is the new frame that comes after the previous frame.
    '''
    cross_correlation_res, displacement = perform_cross_correlation_and_get_displacement(
        next_img_frame,
        curr_x,
        curr_y,
        search_region_width,
        search_region_height,
        mosse_filter
    )
    next_location = [int(curr_x + displacement[0]), int(curr_y + displacement[1])]

    response = cross_correlation_res
    if display_response:
        pu.show_image(response, is_grayscale=False)

    return next_location

# todo: consider how mask can affect template
def update_mosse_filter(curr_x, curr_y, current_frame, filter_height, filter_width, old_A, old_B, desired_gaussian, learning_rate):
    '''
    Returns `updated_mosse_filter`, `updated_A` and `updated_B`
    '''
    preprocessed_extracted_frame, mask = extract_and_preprocess_region(current_frame, curr_x, curr_y, filter_width, filter_height, display_region=False)
    fourier_transformed_input = fft2(preprocessed_extracted_frame)
    A_new = desired_gaussian * np.conj(fourier_transformed_input)
    B_new = fourier_transformed_input * np.conj(fourier_transformed_input)

    updated_A = (1 - learning_rate) * old_A + learning_rate * A_new
    updated_B = (1 - learning_rate) * old_B + learning_rate * B_new

    mosse_filter = updated_A / (updated_B + 1e-5)
    return mosse_filter, updated_A, updated_B