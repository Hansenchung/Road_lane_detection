import cv2
import numpy as np


def create_synthetic_road_video(
    output_path: str = "test_road.mp4",
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    num_frames: int = 150,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    horizon_y = int(height * 0.58)

    for i in range(num_frames):
        # Gentle lateral sway to simulate vehicle motion
        sway = int(35 * np.sin(2 * np.pi * i / num_frames))

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Sky / background above horizon
        frame[:horizon_y, :] = (160, 120, 80)
        # Asphalt road below horizon
        frame[horizon_y:, :] = (55, 55, 55)

        # Road polygon
        road_poly = np.array([[
            (int(width * 0.12) + sway, height),
            (int(width * 0.44) + sway // 2, horizon_y),
            (int(width * 0.56) + sway // 2, horizon_y),
            (int(width * 0.90) + sway, height),
        ]], dtype=np.int32)
        cv2.fillPoly(frame, road_poly, (70, 70, 70))

        # Left white lane line
        cv2.line(
            frame,
            (int(width * 0.16) + sway, height),
            (int(width * 0.46) + sway // 2, horizon_y),
            (240, 240, 240),
            10,
        )

        # Right white lane line
        cv2.line(
            frame,
            (int(width * 0.86) + sway, height),
            (int(width * 0.54) + sway // 2, horizon_y),
            (240, 240, 240),
            10,
        )

        # Center yellow dashed line
        dash_count = 6
        for d in range(dash_count):
            t0 = (d + (i % 15) / 15.0) / dash_count
            t1 = min(t0 + 0.06, 1.0)
            y0 = int(horizon_y + (height - horizon_y) * (t0 ** 1.4))
            y1 = int(horizon_y + (height - horizon_y) * (t1 ** 1.4))
            x0 = int(width * 0.50 + sway * (t0 ** 1.4))
            x1 = int(width * 0.50 + sway * (t1 ** 1.4))
            thickness = max(2, int(2 + 8 * t0))
            cv2.line(frame, (x0, y0), (x1, y1), (0, 215, 255), thickness)

        writer.write(frame)

    writer.release()
    print(f"Saved synthetic video to {output_path}")


if __name__ == "__main__":
    create_synthetic_road_video()