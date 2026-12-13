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

def create_target_response(patch, sigma=2.0, show_kernel=False):
    '''
    Gaussian, peak = 1, centred on pixel (h//2, w//2). `patch` is only used for its shape.
    sigma is in PIXELS (the old 0.01*min(h, w) was well under 1 px: a near-delta target).
    '''
    h, w = patch.shape[:2]
    xx, yy = np.meshgrid(np.arange(w) - w // 2, np.arange(h) - h // 2)
    kernel = np.exp(-0.5 * (xx ** 2 + yy ** 2) / sigma ** 2)
    if show_kernel:
        show_target_response(kernel)
    return kernel

def show_target_response(gaussian_response):
    plt.imshow(gaussian_response, cmap='RdBu')
    plt.show()

def get_initial_MOSSE_filter(list_warped_img: list, target_response, eps=1e-2):
    '''
    `list_warped_img` must already be preprocessed. Returns (filter, A, B).
    A, B are AVERAGED over the samples so that their scale matches the single-frame
    A_new / B_new used in the online update (previously they were sums).
    The stored filter is H* = A / B, so response = ifft2(fft2(patch) * filter).
    '''
    G = fft2(target_response)
    A = np.zeros(G.shape, dtype=np.complex128)
    B = np.zeros(G.shape, dtype=np.float64)
    for img in list_warped_img:
        F = fft2(img)
        A += G * np.conj(F)
        B += (F * np.conj(F)).real
    A /= len(list_warped_img)
    B /= len(list_warped_img)
    return A / (B + eps), A, B

def extract_and_preprocess_region(frame, curr_x, curr_y, width, height, display_region=False):
    '''Raw RGB/gray frame -> preprocessed (height, width) float patch + mask.'''
    gray = pu.convert_to_grayscale(frame)
    patch, mask = pu.extract_template(gray, curr_x, curr_y, width, height, display_template=display_region)
    return pu.apply_preprocessing_pipeline_to_image(patch, mask), mask

def compute_psr(response, exclude=5):
    '''Peak-to-sidelobe ratio: confidence measure for the tracking result.'''
    r, c = np.unravel_index(np.argmax(response), response.shape)
    peak = response[r, c]
    side = np.ones(response.shape, dtype=bool)
    side[max(0, r - exclude):r + exclude + 1, max(0, c - exclude):c + exclude + 1] = False
    sl = response[side]
    return (peak - sl.mean()) / (sl.std() + 1e-5)

def perform_cross_correlation_and_get_displacement(frame, curr_x, curr_y, width, height, mosse_filter, return_peak=False):
    '''
    Crop a filter-sized window at the previous position, preprocess, multiply by the
    filter in Fourier space and invert. The peak's offset from the window centre
    (w//2, h//2) is the target's displacement. Returns (response, (dx, dy), psr).
    '''
    patch, _ = extract_and_preprocess_region(frame, curr_x, curr_y, width, height)
    response = np.real(ifft2(fft2(patch) * mosse_filter))
    peak_y, peak_x = np.unravel_index(np.argmax(response), response.shape)
    displacement = (int(peak_x - width // 2), int(peak_y - height // 2))
    if return_peak:
        return response, displacement, compute_psr(response), float(response.max())
    return response, displacement, compute_psr(response)

def search_wide_region(frame, curr_x, curr_y, width, height, search_w, search_h, mosse_filter):
    '''
    Fallback when the target is not found near the previous position. Slides a
    filter-sized window over a (search_w x search_h) area in steps of half a window,
    runs the normal Fourier response in each, and keeps the strongest peak.
    Returns ([x, y], psr, peak).
    '''
    step_x, step_y = max(1, width // 2), max(1, height // 2)
    reach_x, reach_y = max(0, (search_w - width) // 2), max(0, (search_h - height) // 2)
    xs = sorted(set(range(-reach_x, reach_x + 1, step_x)) | {-reach_x, reach_x, 0})
    ys = sorted(set(range(-reach_y, reach_y + 1, step_y)) | {-reach_y, reach_y, 0})
    best = None
    for oy in ys:
        for ox in xs:
            _, (dx, dy), psr, peak = perform_cross_correlation_and_get_displacement(
                frame, curr_x + ox, curr_y + oy, width, height, mosse_filter, return_peak=True)
            if best is None or peak > best[2]:
                best = ([curr_x + ox + dx, curr_y + oy + dy], psr, peak)
    return best

def get_next_location(curr_x, curr_y, frame, width, height, mosse_filter, display_response=False):
    '''Returns ([new_x, new_y], psr).'''
    response, disp, psr = perform_cross_correlation_and_get_displacement(
        frame, curr_x, curr_y, width, height, mosse_filter)
    if display_response:
        pu.show_image(response, is_grayscale=False)
    return [curr_x + disp[0], curr_y + disp[1]], psr

def update_mosse_filter(curr_x, curr_y, current_frame, filter_height, filter_width,
                        old_A, old_B, desired_gaussian, learning_rate, eps=1e-2):
    '''Running-average update. Returns (filter, A, B).'''
    patch, _ = extract_and_preprocess_region(current_frame, curr_x, curr_y, filter_width, filter_height)
    F = fft2(patch)
    A = (1 - learning_rate) * old_A + learning_rate * desired_gaussian_fft(desired_gaussian) * np.conj(F)
    B = (1 - learning_rate) * old_B + learning_rate * (F * np.conj(F)).real
    return A / (B + eps), A, B

def desired_gaussian_fft(g):
    return fft2(g)