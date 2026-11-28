from dataclasses import dataclass
import platform
import shutil
import subprocess
import time
import cv2
import numpy as np


@dataclass
class SmoothedLaneFit:
    alpha: float = 0.25
    max_stale_frames: int = 8
    fit: np.ndarray | None = None
    stale_count: int = 0

    def update(self, new_fit: np.ndarray | None) -> np.ndarray | None:
        if new_fit is not None:
            new_vec = np.asarray(new_fit, dtype=np.float64)
            if self.fit is None:
                self.fit = new_vec
            else:
                self.fit = self.alpha * new_vec + (1.0 - self.alpha) * self.fit
            self.stale_count = 0
            return self.fit

        if self.fit is not None and self.stale_count < self.max_stale_frames:
            self.stale_count += 1
            return self.fit

        self.fit = None
        return None


class LaneSmoother:
    def __init__(self, alpha: float = 0.25, max_stale_frames: int = 8) -> None:
        self.left = SmoothedLaneFit(alpha=alpha, max_stale_frames=max_stale_frames)
        self.right = SmoothedLaneFit(alpha=alpha, max_stale_frames=max_stale_frames)

    def update(
        self, left_fit: np.ndarray | None, right_fit: np.ndarray | None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.left.update(left_fit), self.right.update(right_fit)


@dataclass
class LaneMetrics:
    curvature_m: float | None
    offset_m: float | None


@dataclass
class DepartureAlertState:
    threshold_m: float = 0.75
    min_trigger_frames: int = 3
    cooldown_sec: float = 1.5
    consecutive_over: int = 0
    last_beep_time: float = 0.0
    alert_active: bool = False
    direction: str | None = None

    def update(self, offset_m: float | None) -> tuple[bool, str | None]:
        if offset_m is None:
            self.consecutive_over = 0
            self.alert_active = False
            self.direction = None
            return False, None

        if abs(offset_m) > self.threshold_m:
            self.consecutive_over += 1
            self.direction = "RIGHT" if offset_m > 0 else "LEFT"
            if self.consecutive_over >= self.min_trigger_frames:
                self.alert_active = True
                now = time.monotonic()
                if now - self.last_beep_time >= self.cooldown_sec:
                    self.last_beep_time = now
                    play_alert_tone()
                return True, self.direction
        else:
            self.consecutive_over = 0
            self.alert_active = False
            self.direction = None

        return False, None


def play_alert_tone() -> None:
    """Non-blocking alert sound when supported by the OS."""
    system_name = platform.system()
    try:
        if system_name == "Windows":
            import winsound

            winsound.Beep(1100, 120)
        elif system_name == "Darwin" and shutil.which("afplay"):
            subprocess.Popen(
                ["afplay", "/System/Library/Sounds/Ping.aiff"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif system_name == "Linux" and shutil.which("paplay"):
            subprocess.Popen(
                ["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            print("\a", end="", flush=True)
    except OSError:
        pass


def color_and_edge_mask(frame: np.ndarray) -> np.ndarray:
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    white_mask = cv2.inRange(hls, (0, 200, 0), (179, 255, 255))
    yellow_mask = cv2.inRange(hls, (15, 40, 80), (35, 255, 255))
    color_mask = cv2.bitwise_or(white_mask, yellow_mask)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    return cv2.bitwise_or(color_mask, cv2.bitwise_and(edges, color_mask))


def get_perspective_matrices(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    src = np.float32([
        [width * 0.14, height],
        [width * 0.44, height * 0.62],
        [width * 0.56, height * 0.62],
        [width * 0.88, height],
    ])
    dst = np.float32([
        [width * 0.22, height],
        [width * 0.22, 0],
        [width * 0.78, 0],
        [width * 0.78, height],
    ])
    m_forward = cv2.getPerspectiveTransform(src, dst)
    m_inverse = cv2.getPerspectiveTransform(dst, src)
    return m_forward, m_inverse


def fit_lane_polynomials(
    warped_binary: np.ndarray,
    n_windows: int = 9,
    margin: int = 80,
    minpix: int = 40,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
    h, w = warped_binary.shape
    histogram = np.sum(warped_binary[h // 2 :, :], axis=0)
    midpoint = w // 2

    leftx_base = int(np.argmax(histogram[:midpoint]))
    rightx_base = int(np.argmax(histogram[midpoint:])) + midpoint

    window_height = h // n_windows
    nonzero = warped_binary.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds: list[np.ndarray] = []
    right_lane_inds: list[np.ndarray] = []

    for win in range(n_windows):
        win_y_low = h - (win + 1) * window_height
        win_y_high = h - win * window_height

        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xleft_low)
            & (nonzerox < win_xleft_high)
        ).nonzero()[0]
        good_right = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xright_low)
            & (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left)
        right_lane_inds.append(good_right)

        if len(good_left) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left]))
        if len(good_right) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right]))

    left_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=int)
    right_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=int)

    left_fit = np.polyfit(nonzeroy[left_inds], nonzerox[left_inds], 2) if len(left_inds) > 100 else None
    right_fit = np.polyfit(nonzeroy[right_inds], nonzerox[right_inds], 2) if len(right_inds) > 100 else None

    return left_fit, right_fit, nonzeroy, nonzerox


def compute_lane_metrics(
    frame_shape: tuple[int, int, int],
    left_fit: np.ndarray | None,
    right_fit: np.ndarray | None,
    nonzeroy: np.ndarray,
    nonzerox: np.ndarray,
    ym_per_pix: float = 30.0 / 720.0,
    xm_per_pix: float = 3.7 / 700.0,
) -> LaneMetrics:
    if left_fit is None or right_fit is None or len(nonzeroy) == 0:
        return LaneMetrics(curvature_m=None, offset_m=None)

    h, w, _ = frame_shape
    y_eval_pix = float(h - 1)
    y_eval_m = y_eval_pix * ym_per_pix

    ploty_pix = np.linspace(int(h * 0.62), h - 1, num=100)
    left_x_pix = left_fit[0] * ploty_pix**2 + left_fit[1] * ploty_pix + left_fit[2]
    right_x_pix = right_fit[0] * ploty_pix**2 + right_fit[1] * ploty_pix + right_fit[2]

    ploty_m = ploty_pix * ym_per_pix
    left_fit_m = np.polyfit(ploty_m, left_x_pix * xm_per_pix, 2)
    right_fit_m = np.polyfit(ploty_m, right_x_pix * xm_per_pix, 2)

    def radius_from_fit_m(fit_m: np.ndarray) -> float:
        a, b, _ = fit_m
        denom = abs(2.0 * a)
        if denom < 1e-6:
            return 9999.0
        return float(((1.0 + (2.0 * a * y_eval_m + b) ** 2) ** 1.5) / denom)

    curvature_m = 0.5 * (radius_from_fit_m(left_fit_m) + radius_from_fit_m(right_fit_m))

    left_bottom_x = left_fit[0] * y_eval_pix**2 + left_fit[1] * y_eval_pix + left_fit[2]
    right_bottom_x = right_fit[0] * y_eval_pix**2 + right_fit[1] * y_eval_pix + right_fit[2]
    lane_center_pix = 0.5 * (left_bottom_x + right_bottom_x)
    car_center_pix = w / 2.0
    offset_m = float((car_center_pix - lane_center_pix) * xm_per_pix)

    return LaneMetrics(curvature_m=curvature_m, offset_m=offset_m)


def draw_lane_overlay(
    frame: np.ndarray,
    left_fit: np.ndarray | None,
    right_fit: np.ndarray | None,
    m_inv: np.ndarray,
    metrics: LaneMetrics,
    alert_active: bool,
    departure_dir: str | None,
    threshold_m: float,
) -> np.ndarray:
    out = frame.copy()
    if left_fit is not None and right_fit is not None:
        h, w, _ = frame.shape
        y_min = int(h * 0.62)
        ploty = np.linspace(y_min, h - 1, num=100)

        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

        warp_canvas = np.zeros_like(frame)
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.int32)
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))], dtype=np.int32)
        pts = np.hstack((pts_left, pts_right))

        fill_color = (0, 60, 255) if alert_active else (0, 255, 100)
        left_color = (0, 0, 255) if (alert_active and departure_dir == "LEFT") else (0, 255, 0)
        right_color = (0, 0, 255) if (alert_active and departure_dir == "RIGHT") else (0, 255, 0)

        cv2.fillPoly(warp_canvas, pts, fill_color)
        cv2.polylines(warp_canvas, pts_left, isClosed=False, color=left_color, thickness=12)
        cv2.polylines(warp_canvas, pts_right, isClosed=False, color=right_color, thickness=12)

        unwarped = cv2.warpPerspective(warp_canvas, m_inv, (w, h))
        out = cv2.addWeighted(out, 1.0, unwarped, 0.35, 0.0)

    if metrics.curvature_m is not None and metrics.offset_m is not None:
        side = "right" if metrics.offset_m >= 0 else "left"
        curv_text = (
            "Radius of Curvature: Straight (> 9999 m)"
            if metrics.curvature_m >= 9999.0
            else f"Radius of Curvature: {metrics.curvature_m:.1f} m"
        )
        offset_text = f"Vehicle Offset: {abs(metrics.offset_m):.2f} m {side} (Limit: {threshold_m:.2f} m)"

        cv2.putText(out, curv_text, (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.putText(out, offset_text, (30, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    if alert_active and departure_dir:
        w = out.shape[1]
        cv2.rectangle(out, (25, 105), (min(w - 25, 660), 155), (0, 0, 210), -1)
        banner_text = f"LANE DEPARTURE WARNING: DRIFTING {departure_dir}"
        cv2.putText(out, banner_text, (40, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    return out


def process_frame_with_ldw(
    frame: np.ndarray,
    m_fwd: np.ndarray,
    m_inv: np.ndarray,
    smoother: LaneSmoother,
    alerter: DepartureAlertState,
) -> np.ndarray:
    h, w, _ = frame.shape
    mask = color_and_edge_mask(frame)
    warped = cv2.warpPerspective(mask, m_fwd, (w, h), flags=cv2.INTER_NEAREST)
    raw_left, raw_right, nonzeroy, nonzerox = fit_lane_polynomials(warped)
    smooth_left, smooth_right = smoother.update(raw_left, raw_right)
    metrics = compute_lane_metrics(frame.shape, smooth_left, smooth_right, nonzeroy, nonzerox)
    alert_active, departure_dir = alerter.update(metrics.offset_m)
    return draw_lane_overlay(
        frame,
        smooth_left,
        smooth_right,
        m_inv,
        metrics,
        alert_active,
        departure_dir,
        alerter.threshold_m,
    )


def run_video(
    source: str | int = "test_road.mp4",
    alpha: float = 0.25,
    departure_threshold_m: float = 0.75,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        return

    h, w, _ = first_frame.shape
    m_fwd, m_inv = get_perspective_matrices(w, h)
    smoother = LaneSmoother(alpha=alpha, max_stale_frames=8)
    alerter = DepartureAlertState(threshold_m=departure_threshold_m, min_trigger_frames=3)

    frame = first_frame
    while True:
        out = process_frame_with_ldw(frame, m_fwd, m_inv, smoother, alerter)
        cv2.imshow("Lane Detection & LDW (Press Q to quit)", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        ret, frame = cap.read()
        if not ret:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_video("test_road.mp4", alpha=0.25, departure_threshold_m=0.75)
    