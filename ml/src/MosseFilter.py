import numpy as np

import MosseUtils as mu
import PreprocessingUtils as pu

class MosseFilter():
    def __init__(self, x:int, y:int, template_height:int, template_width:int, search_region_width:int, search_region_height:int, frames:list, lr=0.005):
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

    def add_frame(self, frame):
        self.frame.append(frame)

    def initialise_mosse_filter(self):
        starting_frame = self.frames[0]
        del self.frames[0]

        template, _ = mu.extract_and_preprocess_region(starting_frame, self.x, self.y, self.template_width, self.template_height, display_region=False)
        self.target_response = mu.create_target_response(template, 0.01 * min(self.template_height, self.template_width))
        list_warped_transforms = mu.generate_warped_images_of_patch(template)

        self.mosse_filter, self.A, self.B = mu.get_initial_MOSSE_filter(list_warped_transforms, self.target_response)

    def update_mosse_filter(self, current_frame):
        self.mosse_filter, self.A, self.B = mu.update_mosse_filter(self.x, self.y, current_frame, self.template_height, self.template_width, self.A, self.B, self.target_response, self.learning_rate)

    def get_next_location(self):
        '''
        Returns the new coordinates. 
        '''
        is_initialise_new_filter = self.mosse_filter is None

        if is_initialise_new_filter:
            self.initialise_mosse_filter()

        current_frame = self.frames[0]
        del self.frames[0]
        new_coordinates = mu.get_next_location(self.x, self.y, current_frame, self.search_region_width, self.search_region_height, self.mosse_filter, display_response=False)
        # this is also a debug statement
        grayscale_frame = pu.convert_to_grayscale(current_frame)
        pu.extract_template(grayscale_frame, self.x, self.y, self.search_region_width, self.search_region_height)
        self.x = new_coordinates[0]
        self.y = new_coordinates[1]

        self.update_mosse_filter(current_frame)

        return new_coordinates