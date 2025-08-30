import numpy as np

from object_detection_msgs.msg._object_detection_message import ObjectDetectionMessage
from object_detection_msgs.msg._object_detection_message_vector import ObjectDetectionMessageVector

def yolo_to_corners(box):
    x_min = box.center_x - box.width / 2
    y_min = box.center_y - box.height / 2
    x_max = box.center_x + box.width / 2
    y_max = box.center_y + box.height / 2
    return x_min, y_min, x_max, y_max

def corners_to_yolo(x_min, y_min, x_max, y_max):
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    return center_x, center_y, width, height

def non_maximum_suppression(boxes, iou_threshold):
    if len(boxes) == 0:
        return []

    corners_boxes = [yolo_to_corners(box) for box in boxes]
    scores = np.array([box.confidence for box in boxes])
    corners_boxes = np.array(corners_boxes)

    x1 = corners_boxes[:, 0]
    y1 = corners_boxes[:, 1]
    x2 = corners_boxes[:, 2]
    y2 = corners_boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep

def main():
    boxes = [
        ObjectDetectionMessage(class_id=0, class_name="tank", center_x=0.4, center_y=0.4, width=0.2, height=0.2, confidence=0.9),
        ObjectDetectionMessage(class_id=0, class_name="tank", center_x=0.5, center_y=0.5, width=0.2, height=0.2, confidence=0.85),
        ObjectDetectionMessage(class_id=0, class_name="tank", center_x=0.6, center_y=0.6, width=0.2, height=0.2, confidence=0.75)
    ]

    iou_threshold = 0.1
    keep_indices = non_maximum_suppression(boxes, iou_threshold)
    filtered_boxes = [boxes[i] for i in keep_indices]

    for box in filtered_boxes:
        print(f"Filtered Box: Class ID: {box.class_id}, Class Name: {box.class_name}, "
              f"Center X: {box.center_x}, Center Y: {box.center_y}, Width: {box.width}, Height: {box.height}, Confidence: {box.confidence}")


if __name__ == "__main__":
    main()
