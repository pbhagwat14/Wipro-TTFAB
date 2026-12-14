from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


# Approximate token cost per standard 512px image frame in Gemini multimodal models.
TOKENS_PER_IMAGE_ESTIMATE = 258


@dataclass(slots=True)
class BufferedFrame:
    """A retained keyframe with lightweight visual descriptors and timestamp."""

    jpeg_bytes: bytes
    timestamp: float
    change_score: float
    reason: str  # "initial" | "motion" | "speech_motion" | "heartbeat"
    thumb_bgr: np.ndarray
    dhash: int


@dataclass(slots=True)
class VisualStats:
    """Live efficiency metrics for dynamic visual frame filtering."""

    frames_received: int = 0
    frames_kept: int = 0
    frames_dropped: int = 0
    keyframes_sent_to_vlm: int = 0
    last_change_score: float = 0.0
    last_keep_reason: str = ""
    total_process_ms: float = 0.0

    @property
    def drop_ratio_pct(self) -> float:
        if self.frames_received == 0:
            return 0.0
        return (self.frames_dropped / self.frames_received) * 100.0

    @property
    def avg_process_ms(self) -> float:
        if self.frames_received == 0:
            return 0.0
        return self.total_process_ms / self.frames_received

    @property
    def estimated_tokens_without_filter(self) -> int:
        return self.frames_received * TOKENS_PER_IMAGE_ESTIMATE

    @property
    def estimated_tokens_sent(self) -> int:
        return self.keyframes_sent_to_vlm * TOKENS_PER_IMAGE_ESTIMATE

    @property
    def estimated_tokens_saved(self) -> int:
        return max(0, self.estimated_tokens_without_filter - self.estimated_tokens_sent)

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "frames_received": self.frames_received,
            "frames_kept": self.frames_kept,
            "frames_dropped": self.frames_dropped,
            "drop_ratio_pct": round(self.drop_ratio_pct, 1),
            "keyframes_sent_to_vlm": self.keyframes_sent_to_vlm,
            "estimated_tokens_without_filter": self.estimated_tokens_without_filter,
            "estimated_tokens_sent": self.estimated_tokens_sent,
            "estimated_tokens_saved": self.estimated_tokens_saved,
            "last_change_score": round(self.last_change_score, 4),
            "last_keep_reason": self.last_keep_reason,
            "avg_process_ms": round(self.avg_process_ms, 2),
        }


def _compute_dhash(gray_64: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) on a 9x8 downscaled patch."""
    small = cv2.resize(gray_64, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class DynamicVisualBuffer:
    """Maintains a token-optimized rolling buffer of semantically distinct keyframes."""

    def __init__(
        self,
        max_frames: int = 12,
        diff_threshold: float = 0.06,
        heartbeat_sec: float = 3.0,
        max_keyframes_per_turn: int = 4,
        target_width: int = 512,
        jpeg_quality: int = 75,
    ) -> None:
        self.max_frames = max_frames
        self.diff_threshold = diff_threshold
        self.heartbeat_sec = heartbeat_sec
        self.max_keyframes_per_turn = max_keyframes_per_turn
        self.target_width = target_width
        self.jpeg_quality = jpeg_quality

        self._buffer: deque[BufferedFrame] = deque(maxlen=max_frames)
        self.stats = VisualStats()

    def clear(self) -> None:
        self._buffer.clear()
        self.stats = VisualStats()

    def ingest_jpeg(
        self, jpeg_bytes: bytes, user_speaking: bool = False, timestamp: float | None = None
    ) -> tuple[bool, float, str]:
        """Evaluate an incoming JPEG frame and keep only if visually informative.

        Returns:
            (kept, change_score, reason)
        """
        t0 = time.perf_counter()
        now = timestamp if timestamp is not None else time.time()
        self.stats.frames_received += 1

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            self.stats.frames_dropped += 1
            return False, 0.0, "decode_error"

        thumb_bgr = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
        thumb_gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY)
        dhash = _compute_dhash(thumb_gray)

        keep = False
        reason = "dropped_redundant"
        change_score = 0.0

        if not self._buffer:
            keep = True
            change_score = 1.0
            reason = "initial"
        else:
            prev = self._buffer[-1]
            # Color-aware Normalized Mean Absolute Difference [0..1]
            mad = float(
                np.mean(np.abs(thumb_bgr.astype(np.float32) - prev.thumb_bgr.astype(np.float32)))
                / 255.0
            )
            # Normalized dHash distance [0..1]
            hash_dist = _hamming_distance(dhash, prev.dhash) / 64.0
            change_score = max(mad, 0.6 * mad + 0.4 * hash_dist)

            elapsed = now - prev.timestamp
            if change_score >= self.diff_threshold:
                keep = True
                reason = "motion"
            elif user_speaking and elapsed >= 0.8 and change_score >= (self.diff_threshold * 0.5):
                keep = True
                reason = "speech_motion"
            elif elapsed >= self.heartbeat_sec:
                keep = True
                reason = "heartbeat"

        self.stats.last_change_score = change_score

        if keep:
            resized_jpeg = self._downscale_jpeg(img, jpeg_bytes)
            self._buffer.append(
                BufferedFrame(
                    jpeg_bytes=resized_jpeg,
                    timestamp=now,
                    change_score=change_score,
                    reason=reason,
                    thumb_bgr=thumb_bgr,
                    dhash=dhash,
                )
            )
            self.stats.frames_kept += 1
            self.stats.last_keep_reason = reason
        else:
            self.stats.frames_dropped += 1

        self.stats.total_process_ms += (time.perf_counter() - t0) * 1000.0
        return keep, change_score, reason

    def _downscale_jpeg(self, img: np.ndarray, original_jpeg: bytes) -> bytes:
        h, w = img.shape[:2]
        if w <= self.target_width:
            return original_jpeg
        scale = self.target_width / float(w)
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (self.target_width, new_h), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        return enc.tobytes() if ok else original_jpeg

    def get_keyframes_for_turn(
        self, window_sec: float = 12.0, now: float | None = None
    ) -> list[bytes]:
        """Select up to `max_keyframes_per_turn` distinct recent frames for VLM inference."""
        if not self._buffer:
            return []

        ref_now = now if now is not None else time.time()
        candidates = [f for f in self._buffer if (ref_now - f.timestamp) <= window_sec]
        if not candidates:
            candidates = [self._buffer[-1]]

        # Always prioritize the latest frame, plus earlier high-change frames
        if len(candidates) <= self.max_keyframes_per_turn:
            selected = candidates
        else:
            latest = candidates[-1]
            earlier = candidates[:-1]
            # Sort earlier frames by change_score descending, pick top (k-1), then restore time order
            top_earlier = sorted(earlier, key=lambda f: f.change_score, reverse=True)[
                : self.max_keyframes_per_turn - 1
            ]
            selected = sorted([*top_earlier, latest], key=lambda f: f.timestamp)

        self.stats.keyframes_sent_to_vlm += len(selected)
        return [f.jpeg_bytes for f in selected]
