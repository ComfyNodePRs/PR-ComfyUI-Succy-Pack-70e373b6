"""Cache independently decodable picture segments in ComfyUI temp and remux them with the finished soundtrack."""
import hashlib
import json
import os
import tempfile
from fractions import Fraction
from pathlib import Path

import av


def segment(folder, frames, rate):
    h, w = frames.shape[1:3]
    digest = hashlib.sha256(f"h264-crf18-v1/{rate}/{w}/{h}".encode())
    def rgb(frame):
        if not frame.is_floating_point():       # D-724: the film nobody reads IMAGE from is uint8 already
            return frame[..., :3].cpu().contiguous().numpy()
        return frame[..., :3].detach().clamp(0,1).mul(255).round().byte().cpu().contiguous().numpy()
    for frame in frames:
        digest.update(rgb(frame))
    path = folder/(digest.hexdigest()+".mp4")
    if path.exists():
        return path
    fd, staging = tempfile.mkstemp(suffix=".mp4", dir=folder)
    os.close(fd)
    try:
        with av.open(staging, "w") as out:
            s = out.add_stream("libx264", rate=rate)
            s.width, s.height, s.pix_fmt = w, h, "yuv420p" if not (w%2 or h%2) else "yuv444p"
            s.options = {"crf":"18", "bf":"0", "sc_threshold":"0"}
            for i, frame in enumerate(frames):
                picture = av.VideoFrame.from_ndarray(rgb(frame), format="rgb24")
                picture.pts = i
                for packet in s.encode(picture):
                    out.mux(packet)
            for packet in s.encode():
                out.mux(packet)
        os.replace(staging, path)
    finally:
        try:
            Path(staging).unlink(missing_ok=True)
        except OSError:                     # D-698: Windows still holding it must not take the place of a Stop
            pass
    return path


def write(path, frames, audio, fps, lengths, meta):
    """The first picture of every segment is a keyframe. Packets stay encoded across the cut. — Succubus"""
    if sum(lengths) != len(frames) or not lengths or min(lengths) <= 0:
        raise ValueError("Scene lengths must cover the displayed film.")
    rate = Fraction(fps).limit_denominator(1001)
    folder = Path(path).parent/"succy_scene_parts"
    folder.mkdir(parents=True, exist_ok=True)
    parts, start = [], 0
    for length in lengths:
        parts.append(segment(folder, frames[start:start+length], rate))
        start += length
    with av.open(str(parts[0])) as template, av.open(str(path), "w", options={"movflags":"use_metadata_tags"}) as out:
        video = out.add_stream_from_template(template.streams.video[0])
        out.metadata.update(meta or {})
        if audio is not None:
            from _succy_image import _fit_rate, _mux_audio
            audio = _fit_rate(audio, "aac")
            layout = "stereo" if audio["waveform"].shape[1] > 1 else "mono"
            sound = out.add_stream("aac", rate=audio["sample_rate"], layout=layout)
        i = 0
        for part in parts:
            with av.open(str(part)) as src:
                for packet in src.demux(video=0):
                    if packet.dts is None:
                        continue
                    packet.pts = packet.dts = i
                    packet.duration, packet.time_base, packet.stream = 1, 1/rate, video
                    out.mux(packet)
                    i += 1
        if audio is not None:
            _mux_audio(out, sound, audio)



def whole(path, frames, audio, fps, meta, shape):
    """D-722: the player's whole film, each frame through the same two buffers. ComfyUI's save_to makes a new float frame per
    frame, and with MIMALLOC_PURGE_DELAY=0 (main.py) each one is fresh pages: 10 frames/s in her Run, ~75 here. — Succubus"""
    import torch
    h, w = int(shape[1]), int(shape[2])
    scaled, picture = torch.empty((h, w, 3)), torch.empty((h, w, 3), dtype=torch.uint8)
    pixels = picture.numpy()
    tags = {k: json.dumps(v) for k, v in (meta or {}).items()}     # as ComfyUI's save_to: her prompt / workflow are dicts
    with av.open(str(path), "w", options={"movflags":"use_metadata_tags"}) as out:
        out.metadata.update(tags)
        video = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        video.width, video.height, video.pix_fmt = w, h, "yuv420p" if not (w%2 or h%2) else "yuv444p"
        video.options = {"crf":"18"}
        if audio is not None:
            from _succy_image import _fit_rate, _mux_audio
            audio = _fit_rate(audio, "aac")
            sound = out.add_stream("aac", rate=audio["sample_rate"], layout="stereo" if audio["waveform"].shape[1] > 1 else "mono")
        for frame in frames:
            if not frame.is_floating_point():   # D-724: the film nobody reads IMAGE from is uint8 already
                picture.copy_(frame[..., :3])
            else:
                torch.mul(frame[..., :3], 255, out=scaled)
                picture.copy_(scaled.clamp_(0, 255))
            for packet in video.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
        if audio is not None:
            _mux_audio(out, sound, audio)
