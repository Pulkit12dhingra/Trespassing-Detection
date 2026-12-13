"""Small, dependency-free helpers for camera capture handling."""


def read_camera_frame(capture):
    """Return a captured frame, or ``None`` when the read is unusable."""
    try:
        success, frame = capture.read()
    except (AttributeError, TypeError, ValueError):
        return None

    if not success or frame is None:
        return None
    return frame
