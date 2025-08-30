from backend_pytorch import *
from sampler import *
from desampler import *

USE_IMG_SUBSAMPLING = True

class ObjectDetector():
    def __init__(self, model_id: int, use_subsampling: bool):
        
        video_source = "/home/uarsnuc6/Videos/video_rgb87_cut.mp4"
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise RuntimeError(f"❌ Could not open video source: {video_source}")
        
        self.sampler = Sampler(overlay=0.5)
        self.desampler = Desampler()
        self.detector = BackendPytorch(model_id=model_id)
        self.use_subsampling = use_subsampling

        if model_id == 0:
            output_path = f"/home/uarsnuc6/Videos/rgb87_uamt_c30.mp4"
        elif model_id == 1:
            output_path = f"/home/uarsnuc6/Videos/rgb87_uamt_c30_subsampling.mp4"
        elif model_id == 2:
            output_path = f"/home/uarsnuc6/Videos/rgb87_v11_c30.mp4"
        elif model_id == 3:
            output_path = f"/home/uarsnuc6/Videos/rgb87_v11_c30_subsampling.mp4"
        elif model_id == 4:
            output_path = f"/home/uarsnuc6/Videos/rgb87_v11visdrone_c30.mp4"
        elif model_id == 5:
            output_path = f"/home/uarsnuc6/Videos/rgb87_v11visdrone_c30_subsampling.mp4"

        self.out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920,1080))

    def _draw_detections(self, image, detections):
        draw_image = image.copy()
        h, w, _ = image.shape

        for detection in detections.detections:
            if detection.confidence < 0.3:
                continue  # skip low-confidence detections

            x0 = int((detection.center_x - detection.width/2) * w)
            x1 = int((detection.center_x + detection.width/2) * w)
            y0 = int((detection.center_y - detection.height/2) * h)
            y1 = int((detection.center_y + detection.height/2) * h)

            start_point = (x0, y0)
            end_point = (x1, y1)
            cv2.rectangle(
                draw_image, start_point, end_point, color=(2, 250, 242), thickness=2
            )

            cv2.putText(
                draw_image,
                f"{detection.class_name} - {detection.confidence:0.4f}",
                (int(x0), int(y0) - 10),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=(255, 255, 255),
                thickness=2,
            )
        return draw_image

    def run(self):
        frameCounter = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("⚠️ End of video stream or cannot fetch frame.")
                break

            if frameCounter % 5 == 0:
                if self.use_subsampling:
                    sample_size = (640, 640)
                    image_size = (frame.shape[1], frame.shape[0])
                    propose_samples = self.sampler.propose_samples(sample_size, image_size)

                    detections = list()
                    for sample in propose_samples:
                        detections.append(self.detector.detect(frame[sample[0]:sample[1], sample[2]:sample[3], :]))
                    detections = self.desampler.desample(image_size, propose_samples, detections, 0.9)
                else:
                    detections = self.detector.detect(frame)

                frame_with_dets = self._draw_detections(frame, detections)

                self.out.write(frame_with_dets)
            else:
                self.out.write(frame)

            frameCounter +=1

        self.cap.release()

def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=int, required=True, help="YOLO model ID (e.g. n, s, m, l, x)")
    parser.add_argument(
        "--use_subsampling",
        action="store_true",
        help="Enable image subsampling (default = False)",
    )
    args = parser.parse_args()

    detector = ObjectDetector(
        model_id=args.model_id,
        use_subsampling=args.use_subsampling,
    )

if __name__ == "__main__":
    main(None)
