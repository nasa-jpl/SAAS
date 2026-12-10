from pathlib import Path

import numpy as np

import asteroid_flyby_syssim.nodes.visualization.recording as output_module
from asteroid_flyby_syssim.nodes.visualization.recording import NodeFrameCollector


def test_frame_collector_writes_image_and_mask_with_shared_gif_writer(monkeypatch, tmp_path):
    calls = []

    def fake_write(path: Path, frames: list[np.ndarray], fps: float) -> None:
        calls.append((path.name, len(frames), fps, frames[0].shape))

    monkeypatch.setattr(output_module, "_write_gif_frames", fake_write)
    collector = NodeFrameCollector(
        tmp_path / "camera_render.gif",
        tmp_path / "camera_mask_render.gif",
        fps=20.0,
    )
    collector.initialize()
    collector._image_frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]
    collector._mask_frames = [np.zeros((8, 8), dtype=np.uint8) for _ in range(3)]

    collector.finalize()

    assert calls == [
        ("camera_render.gif", 2, 20.0, (8, 8, 3)),
        ("camera_mask_render.gif", 3, 20.0, (8, 8)),
    ]
