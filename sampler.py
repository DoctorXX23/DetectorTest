import math
import numpy as np

class Sampler:

    def __init__(self, overlay=0.3):
        self.overlay = overlay

    def propose_samples(
        self, sample_size: (int, int), image_size: (int, int)
    ) -> [(int, int, int, int)]:
        output = list()
        s_h, s_w = sample_size
        i_h, i_w = image_size

        s_h = min(s_h, i_h)
        s_w = min(s_w, i_w)

        no_x_steps = math.ceil((i_w - s_w) / (s_w * (1 - self.overlay))) + 1
        no_y_steps = math.ceil((i_h - s_h) / (s_h * (1 - self.overlay))) + 1

        for xx in np.linspace(0, i_w - s_w, num=no_x_steps):
            for yy in np.linspace(0, i_h - s_h, num=no_y_steps):
                x1 = int(math.floor(xx))
                y1 = int(math.floor(yy))
                x2 = int(math.floor(xx + s_w))
                y2 = int(math.floor(yy + s_h))
                output.append((x1, x2, y1, y2))

        return output

    def sample_image(self, image, proposed_samples, sample_size):
        samples = list()
        for proposed_sample in proposed_samples:
            sample = np.zeros((sample_size, sample_size, 3), dtype=np.uint8)
            x1, x2, y1, y2 = proposed_sample
            w = x2 - x1
            h = y2 - y1
            sample[0:h, 0:w, :] = image[y1:y2, x1:x2, :]
            samples.append(sample)
        return samples

def main():

    img = np.zeros((1280, 720, 3), dtype=int)

    sampler = Sampler(0.3)
    proposed_samples = sampler.propose_samples((640, 640), (1280, 720))
    samples = sampler.sample_image(img, proposed_samples, 640)
    i = 5

if __name__ == "__main__":
    main()