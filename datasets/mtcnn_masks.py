"""MTCNN landmark-based convex-hull face masks with caching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


@dataclass
class FaceMaskArtifacts:
    mask: np.ndarray
    landmarks: np.ndarray
    bounding_box: np.ndarray
    visualization: np.ndarray


def image_to_rgb_array(image_path: str | Path) -> np.ndarray:
    return np.array(Image.open(image_path).convert("RGB"))


def clip_landmarks(landmarks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    clipped = landmarks.astype(np.float32).copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, w - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, h - 1)
    return clipped


def convex_hull_mask(landmarks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    points = clip_landmarks(landmarks.reshape(-1, 2), shape).astype(np.int32)
    hull = cv2.convexHull(points)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(np.uint8)


def render_landmark_visualization(
    image_rgb: np.ndarray,
    landmarks: np.ndarray,
    bounding_box: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    canvas = image_rgb.copy()
    x1, y1, x2, y2 = bounding_box.astype(int).tolist()
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for x, y in landmarks.astype(int):
        cv2.circle(canvas, (int(x), int(y)), 3, (255, 0, 0), -1)
    if mask is not None:
        overlay = canvas.copy()
        overlay[mask.astype(bool)] = (255, 255, 0)
        canvas = cv2.addWeighted(canvas, 0.75, overlay, 0.25, 0.0)
    return canvas


class MTCNNFaceMaskGenerator:
    def __init__(self, device: str = "cpu", margin: float = 0.10) -> None:
        from facenet_pytorch import MTCNN

        self.detector = MTCNN(keep_all=False, device=device, margin=margin)
        self.device = device

    def detect(self, image_path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
        image = Image.open(image_path).convert("RGB")
        boxes, probs, landmarks = self.detector.detect(image, landmarks=True)
        if boxes is None or landmarks is None or len(landmarks) == 0:
            return None
        return boxes[0], landmarks[0]

    def generate(self, image_path: str | Path) -> FaceMaskArtifacts | None:
        image_rgb = image_to_rgb_array(image_path)
        detection = self.detect(image_path)
        if detection is None:
            return None
        bounding_box, landmarks = detection
        mask = convex_hull_mask(landmarks, image_rgb.shape[:2])
        visualization = render_landmark_visualization(image_rgb, landmarks, bounding_box, mask)
        return FaceMaskArtifacts(
            mask=mask,
            landmarks=landmarks.astype(np.float32),
            bounding_box=np.array(bounding_box, dtype=np.float32),
            visualization=visualization,
        )


def artifact_paths(
    base_dir: str | Path,
    sample_id: str,
    *,
    visualization_dir: str | Path | None = None,
    metadata_dir: str | Path | None = None,
) -> dict[str, Path]:
    base_dir = Path(base_dir)
    visualization_dir = Path(visualization_dir) if visualization_dir is not None else base_dir.parent / "mask_visualizations"
    metadata_dir = Path(metadata_dir) if metadata_dir is not None else base_dir.parent / "mask_metadata"
    visualization_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    return {
        "mask": base_dir / f"{sample_id}.npy",
        "visualization": visualization_dir / f"{sample_id}.png",
        "metadata": metadata_dir / f"{sample_id}.json",
    }


def save_artifacts(paths: dict[str, Path], artifacts: FaceMaskArtifacts) -> None:
    paths["mask"].parent.mkdir(parents=True, exist_ok=True)
    np.save(paths["mask"], artifacts.mask.astype(np.uint8))
    Image.fromarray(artifacts.visualization).save(paths["visualization"])
    payload = {
        "bounding_box": artifacts.bounding_box.tolist(),
        "landmarks": artifacts.landmarks.tolist(),
        "mask_shape": list(artifacts.mask.shape),
        "visualization_path": str(paths["visualization"]),
        "mask_path": str(paths["mask"]),
    }
    paths["metadata"].write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_cached_artifacts(paths: dict[str, Path]) -> dict[str, Any] | None:
    if not (paths["mask"].exists() and paths["metadata"].exists() and paths["visualization"].exists()):
        return None
    payload = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    return {
        "mask": np.load(paths["mask"]).astype(np.uint8),
        "landmarks": np.array(payload["landmarks"], dtype=np.float32),
        "bounding_box": np.array(payload["bounding_box"], dtype=np.float32),
        "visualization_path": payload["visualization_path"],
        "mask_path": payload["mask_path"],
    }


def generate_cached_mask(
    image_path: str | Path,
    sample_id: str,
    *,
    masks_dir: str | Path,
    visualization_dir: str | Path | None = None,
    metadata_dir: str | Path | None = None,
    generator: MTCNNFaceMaskGenerator | None = None,
) -> dict[str, Any]:
    paths = artifact_paths(
        masks_dir,
        sample_id,
        visualization_dir=visualization_dir,
        metadata_dir=metadata_dir,
    )
    cached = load_cached_artifacts(paths)
    if cached is not None:
        return cached
    if generator is None:
        raise ValueError("A generator is required when cache artifacts do not already exist.")
    artifacts = generator.generate(image_path)
    if artifacts is None:
        raise RuntimeError(f"No face detected for mask generation: {image_path}")
    save_artifacts(paths, artifacts)
    return {
        "mask": artifacts.mask.astype(np.uint8),
        "landmarks": artifacts.landmarks,
        "bounding_box": artifacts.bounding_box,
        "visualization_path": str(paths["visualization"]),
        "mask_path": str(paths["mask"]),
    }


def generate_masks_for_metadata(
    metadata: pd.DataFrame,
    masks_dir: str | Path,
    image_col: str = "image_path",
    device: str = "cpu",
    visualization_dir: str | Path | None = None,
    metadata_dir: str | Path | None = None,
) -> pd.DataFrame:
    masks_dir = Path(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    generator = MTCNNFaceMaskGenerator(device=device)
    mask_paths: list[str] = []
    visualization_paths: list[str] = []
    bounding_boxes: list[list[float]] = []
    landmark_sets: list[list[list[float]]] = []

    for idx, row in tqdm(metadata.iterrows(), total=len(metadata), desc="MTCNN masks"):
        image_path = Path(row[image_col])
        sample_id = str(row.get("sample_id", idx))
        cached = generate_cached_mask(
            image_path,
            sample_id,
            masks_dir=masks_dir,
            visualization_dir=visualization_dir,
            metadata_dir=metadata_dir,
            generator=generator,
        )
        mask_paths.append(str(cached["mask_path"]))
        visualization_paths.append(str(cached["visualization_path"]))
        bounding_boxes.append(np.asarray(cached["bounding_box"], dtype=float).tolist())
        landmark_sets.append(np.asarray(cached["landmarks"], dtype=float).tolist())

    out = metadata.copy()
    out["mask_path"] = mask_paths
    out["landmark_visualization_path"] = visualization_paths
    out["bounding_box"] = bounding_boxes
    out["landmarks"] = landmark_sets
    return out


def load_mask(mask_path: str | Path | None, shape: tuple[int, int] | None = None) -> np.ndarray | None:
    if mask_path is None or mask_path == "":
        return None
    path = Path(mask_path)
    if not path.exists():
        return None
    mask = np.load(path).astype(np.uint8)
    if shape is not None and mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.float32)
