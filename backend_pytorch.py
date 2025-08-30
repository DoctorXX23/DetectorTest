import cv2
import cv_bridge
import argparse

from object_detection_msgs.msg._object_detection_message import ObjectDetectionMessage
from object_detection_msgs.msg._object_detection_message_vector import ObjectDetectionMessageVector

from generic_backend import *
from ultralytics import YOLO
from consts import *
# from ultralyticsplus import YOLO, render_result

class BackendPytorch():
    def __init__(self, model_id: int):
        if model_id == 0:
            self.model = YOLO(MODEL_PATH_YOLO_N_PT)
        elif model_id == 1:
            self.model = YOLO(MODEL_PATH_YOLO_N_PT)
        elif model_id == 2:
            self.model = YOLO("yolov11s")
        elif model_id == 3:
            self.model = YOLO("yolov11s")
        elif model_id == 4:
            self.model = YOLO("yolo11s-visdrone.pt")
        elif model_id == 5:
           self.model = YOLO("yolo11s-visdrone.pt")

        if model_id == 0:
            CLASS_NAMES = [
            "armed",
            "light",
            "air",
            "man",
            "camo/struct"
        ]
       
        self.model.to("cpu")

    def detect(self, image) -> ObjectDetectionMessageVector:
        detections = self.model.predict(source=image)
        output = ObjectDetectionMessageVector()
        for det in detections:
            boxes = det.boxes
            if det.boxes.shape[0] > 0:
                for box in boxes:
                    b = box.xywhn[0].detach().cpu().numpy()
                    xc = float(b[0])
                    yc = float(b[1])
                    w = float(b[2])
                    h = float(b[3])
                    cls = int(box.cls.detach().cpu().numpy()[0].item())
                    conf = float(box.conf.detach().cpu().numpy()[0].item())
                    if conf > MODEL_CONF_TH:
                        output.detections.append(ObjectDetectionMessage(class_id=cls, class_name=CLASS_NAMES[cls], center_x=xc, center_y=yc, width=w, height=h, confidence=conf))
        return output
