import math
import numpy as np
from dataclasses import dataclass

from object_detection_msgs.msg._object_detection_message import ObjectDetectionMessage
from object_detection_msgs.msg._object_detection_message_vector import ObjectDetectionMessageVector
# from object_detector.nms import *
from nms import *

class Desampler:

    def __init__(self):
        pass

    def desample(self,
                 image_size: (int, int),
                 proposed_samples: (int, int, int, int),
                 detections: ObjectDetectionMessageVector,
                 nms_iou = 0.2) -> [(int, int, int, int)]:

        normalized_dets = list()
        for i, (ps, det_vec) in enumerate(zip(proposed_samples, detections)):
            for det in det_vec.detections:
                sub_width = ps[3] - ps[2]
                sub_height = ps[1] - ps[0]
                x_min_sub, y_min_sub, x_max_sub, y_max_sub = self.yolo_to_pixel_coordinates(det.center_x,
                                                                                            det.center_y,
                                                                                            det.width,
                                                                                            det.height,
                                                                                            sub_width,
                                                                                            sub_height)
                x_min = x_min_sub + ps[2]
                y_min = y_min_sub + ps[0]
                x_max = x_max_sub + ps[2]
                y_max = y_max_sub + ps[0]
                c_x, c_y, w, h = self.pixel_to_yolo_coordinates(x_min,
                                                                y_min,
                                                                x_max,
                                                                y_max,
                                                                image_size[0],
                                                                image_size[1])

                normalized_dets.append(ObjectDetectionMessage(class_id=det.class_id,
                                                              class_name=det.class_name,
                                                              center_x=c_x,
                                                              center_y=c_y,
                                                              width=w,
                                                              height=h,
                                                              confidence=det.confidence))

        nms_suppressed_idxs = non_maximum_suppression(normalized_dets, 0.1)
        return ObjectDetectionMessageVector(detections=[normalized_dets[i] for i in nms_suppressed_idxs])

    def yolo_to_pixel_coordinates(self, x_center, y_center, width, height, image_width, image_height):
        x_center_abs = x_center * image_width
        y_center_abs = y_center * image_height
        width_abs = width * image_width
        height_abs = height * image_height

        x_min = x_center_abs - width_abs / 2
        y_min = y_center_abs - height_abs / 2
        x_max = x_center_abs + width_abs / 2
        y_max = y_center_abs + height_abs / 2

        return x_min, y_min, x_max, y_max

    def pixel_to_yolo_coordinates(self, x_min, y_min, x_max, y_max, image_width, image_height):
        center_x = (x_min + x_max) / 2 / image_width
        center_y = (y_min + y_max) / 2 / image_height
        width = (x_max - x_min) / image_width
        height = (y_max - y_min) / image_height
        return center_x, center_y, width, height


def main():
    img_size = (1280, 720)
    proposed_samples = [
        (0, 640, 0, 640),
        (0, 640, 320, 960),
        (0, 640, 640, 1280),
        (80, 640, 0, 640),
        (80, 640, 320, 960),
        (80, 640, 640, 1280)
    ]

    detections = [
        ObjectDetectionMessageVector(detections=[ObjectDetectionMessage(class_id=0, class_name="tank", center_x=0.9, center_y=0.5, width=0.2, height=0.2, confidence=0.8)]),
        ObjectDetectionMessageVector(detections=[ObjectDetectionMessage(class_id=0, class_name="tank", center_x=0.5, center_y=0.5, width=0.2, height=0.2, confidence=0.75)]),
        ObjectDetectionMessageVector(detections=[ObjectDetectionMessage(class_id=0, class_name="tank", center_x=0.1, center_y=0.5, width=0.3, height=0.3, confidence=0.65)]),
        ObjectDetectionMessageVector(),
        ObjectDetectionMessageVector(),
        ObjectDetectionMessageVector(),
    ]

    desampler = Desampler()
    dets = desampler.desample(img_size, proposed_samples, detections)

    for box in dets:
        print(f"Filtered Box: Class ID: {box.class_id}, Class Name: {box.class_name}, "
              f"Center X: {box.center_x}, Center Y: {box.center_y}, Width: {box.width}, Height: {box.height}, Confidence: {box.confidence}")


if __name__ == "__main__":
    main()
