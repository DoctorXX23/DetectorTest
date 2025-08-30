import torch

DEVICE = "cpu"
if torch.cuda.is_available():
    DEVICE = "cuda"

CAMERA_DATA_TOPIC = "in_image"
CAMERA_PUB_PERIOD = 0.1
VIDEO_PATH = "/home/default_user/Developer/roj/uamt-object-detection-system/data/leopard_1280_720.mp4"

MODEL_PATH = "/home/uarsnuc6/ws_ros2/src/uamt-object-detection-system/models/"

MODEL_PATH_YOLO_N_PT = "yolov8n_red_aug.pt"


VISDRONE_PATH_YOLOYOLOV8_L = MODEL_PATH + "best.pt"

MODEL_INPUT_IMG_SIZE = 640
MODEL_CONF_TH = 0.1

DETECTION_IMAGE_TOPIC = "out_image"
DETECTION_VECTOR_TOPIC = "out_detections"

CLASS_NAMES = [
    "armed",
    "light",
    "air",
    "man",
    "camo/struct"
]

# CLASS_NAMES = [
#     'pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor'
#     ]

CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush"
]

