"""Real-time webcam demo for StarGAN facial expression translation."""
import argparse
import time
import os
import sys
import urllib.request

# torch must be imported before cv2 on macOS to avoid segfault
import torch
import numpy as np
from PIL import Image
import cv2
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models import Generator
from data.transforms import get_inference_transform

# Path to store the face detection model
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "blaze_face_short_range.tflite")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"


def ensure_model():
    """Download the face detection model if not present."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading face detection model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Saved to {MODEL_PATH}")


class WebcamDemo:
    def __init__(self, checkpoint_path):
        # Use CPU for inference to avoid Metal/MPS conflicts with MediaPipe
        self.device = torch.device("cpu")
        print(f"Using device: {self.device} (CPU forced to avoid Metal conflicts)")
        self.transform = get_inference_transform()

        # Load generator
        self.G = Generator(
            conv_dim=config.G_CONV_DIM,
            c_dim=config.NUM_DOMAINS,
            num_resblocks=config.G_NUM_RESBLOCKS,
        ).to(self.device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if "G_ema" in ckpt:
            self.G.load_state_dict(ckpt["G_ema"])
            print("Loaded EMA generator weights.")
        else:
            self.G.load_state_dict(ckpt["G"])
            print("No EMA weights found, loaded standard generator weights.")
        self.G.eval()
        print(f"Checkpoint: {checkpoint_path}")

        # MediaPipe face detection - force CPU delegate to avoid Metal conflict
        ensure_model()
        base_options = mp.tasks.BaseOptions(
            model_asset_path=MODEL_PATH,
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        )
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.5,
        )
        self.face_detector = mp.tasks.vision.FaceDetector.create_from_options(options)

        # Attribute state (all off initially)
        self.attrs = [0.0] * config.NUM_DOMAINS
        self.attr_names = config.SELECTED_ATTRS

    def detect_face(self, frame):
        """Detect face and return bounding box (x, y, w, h) or None."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.face_detector.detect(mp_image)

        if not results.detections:
            return None

        det = results.detections[0]
        bbox = det.bounding_box
        h, w = frame.shape[:2]

        x = bbox.origin_x
        y = bbox.origin_y
        bw = bbox.width
        bh = bbox.height

        # Add margin
        margin = int(0.3 * max(bw, bh))
        x = max(0, x - margin)
        y = max(0, y - margin)
        bw = min(w - x, bw + 2 * margin)
        bh = min(h - y, bh + 2 * margin)

        return x, y, bw, bh

    @torch.no_grad()
    def translate(self, face_crop):
        """Translate a face crop with current attributes."""
        pil_img = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        target = torch.tensor([self.attrs], dtype=torch.float32, device=self.device)
        output = self.G(tensor, target)

        # Convert back to numpy
        output = output.squeeze(0).cpu()
        output = (output + 1) / 2  # [-1,1] -> [0,1]
        output = output.clamp(0, 1)
        output = (output.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        return output

    def draw_ui(self, frame):
        """Draw attribute controls overlay."""
        y_start = 30

        cv2.putText(frame, "StarGAN Demo - Keys 1-5 toggle attrs, Q quit, S screenshot",
                     (10, y_start - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        for i, (name, val) in enumerate(zip(self.attr_names, self.attrs)):
            color = (0, 255, 0) if val > 0.5 else (0, 0, 255)
            status = "ON" if val > 0.5 else "OFF"
            text = f"[{i+1}] {name}: {status}"
            cv2.putText(frame, text, (10, y_start + 20 * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    def run(self):
        """Main webcam loop."""
        # Create window first on macOS
        cv2.namedWindow("StarGAN Webcam Demo", cv2.WINDOW_NORMAL)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            return

        # Read one frame to initialize
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read from webcam")
            return

        print("\nWebcam demo started!")
        print("Controls:")
        for i, name in enumerate(self.attr_names):
            print(f"  [{i+1}] Toggle {name}")
        print("  [Q] Quit")
        print("  [S] Screenshot")

        screenshot_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            face_bbox = self.detect_face(frame)

            if face_bbox is not None:
                x, y, bw, bh = face_bbox
                face_crop = frame[y:y+bh, x:x+bw]

                if face_crop.size > 0:
                    t0 = time.time()
                    translated_face = self.translate(face_crop)
                    inference_ms = (time.time() - t0) * 1000

                    # Resize translated face back to original crop size
                    translated_resized = cv2.resize(translated_face, (bw, bh))

                    # Blend back into frame
                    display[y:y+bh, x:x+bw] = translated_resized

                    # Draw bbox
                    cv2.rectangle(display, (x, y), (x+bw, y+bh), (0, 255, 0), 2)

                    cv2.putText(display, f"{inference_ms:.1f}ms",
                                (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Side-by-side view
            combined = np.hstack([frame, display])

            self.draw_ui(combined)
            cv2.imshow("StarGAN Webcam Demo", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                path = f"screenshot_{screenshot_count}.png"
                cv2.imwrite(path, combined)
                print(f"Saved: {path}")
                screenshot_count += 1
            elif ord("1") <= key <= ord("5"):
                idx = key - ord("1")
                if idx < config.NUM_DOMAINS:
                    self.attrs[idx] = 1.0 - self.attrs[idx]
                    status = "ON" if self.attrs[idx] > 0.5 else "OFF"
                    print(f"{self.attr_names[idx]}: {status}")

        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="StarGAN Webcam Demo")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint file")
    args = parser.parse_args()

    demo = WebcamDemo(args.checkpoint)
    demo.run()


if __name__ == "__main__":
    main()
