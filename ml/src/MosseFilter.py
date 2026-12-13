import numpy as np

import MOSSEUtils as mu          # was `MosseUtils`: wrong case, fails on Linux/macOS
import PreprocessingUtils as pu


class MosseFilter():
    def __init__(self, x: int, y: int, template_height: int, template_width: int,
                 search_region_width: int, search_region_height: int, frames: list,
                 lr=0.125, sigma=2.0, psr_threshold=7.0, search_peak_threshold=0.25):
        # search_region_* are used only as a fallback scan when the target is lost near the old position.
        self.frames = frames
        self.x = x
        self.y = y
        self.template_height = template_height
        self.template_width = template_width
        self.search_region_width = search_region_width
        self.search_region_height = search_region_height
        self.target_response = None
        self.mosse_filter = None
        self.A = None
        self.B = None
        self.learning_rate = lr
        self.sigma = sigma
        self.psr_threshold = psr_threshold   # skip filter update below this confidence
        self.last_psr = None
        self.last_peak = None
        self.search_peak_threshold = search_peak_threshold  # below this, scan the whole search region
        self.history = []                    # (x, y, psr, peak, filter_updated) per frame, for debugging

    def add_frame(self, frame):
        self.frames.append(frame)            # was self.frame (AttributeError)

    def initialise_mosse_filter(self):
        starting_frame = self.frames.pop(0)
        gray = pu.convert_to_grayscale(starting_frame)
        # RAW patch -> warp -> THEN preprocess each warp (previously warped an already
        # windowed/normalised patch).
        patch, mask = pu.extract_template(gray, self.x, self.y, self.template_width,
                                          self.template_height, display_template=False)
        warped = mu.generate_warped_images_of_patch(patch)
        processed = [pu.apply_preprocessing_pipeline_to_image(w, mask) for w in warped]

        self.target_response = mu.create_target_response(patch, self.sigma)
        self.mosse_filter, self.A, self.B = mu.get_initial_MOSSE_filter(processed, self.target_response)

    def update_mosse_filter(self, current_frame):
        self.mosse_filter, self.A, self.B = mu.update_mosse_filter(
            self.x, self.y, current_frame, self.template_height, self.template_width,
            self.A, self.B, self.target_response, self.learning_rate)

    def get_next_location(self):
        '''Returns the new [x, y].'''
        if self.mosse_filter is None:
            self.initialise_mosse_filter()

        current_frame = self.frames.pop(0)
        _, (dx, dy), self.last_psr, self.last_peak = mu.perform_cross_correlation_and_get_displacement(
            current_frame, self.x, self.y, self.template_width, self.template_height,
            self.mosse_filter, return_peak=True)
        new_coordinates = [self.x + dx, self.y + dy]

        # Target not found close to the old position -> scan the whole search region.
        if self.last_peak < self.search_peak_threshold:
            wide, wide_psr, wide_peak = mu.search_wide_region(
                current_frame, self.x, self.y, self.template_width, self.template_height,
                self.search_region_width, self.search_region_height, self.mosse_filter)
            if wide_peak > self.last_peak:
                new_coordinates, self.last_psr, self.last_peak = wide, wide_psr, wide_peak

        self.x, self.y = new_coordinates
        # only learn from frames where the track is confident (avoids drift / filter poisoning)
        updated = self.last_psr >= self.psr_threshold
        if updated:
            self.update_mosse_filter(current_frame)
        self.history.append((new_coordinates[0], new_coordinates[1], float(self.last_psr), float(self.last_peak), updated))
        return new_coordinates