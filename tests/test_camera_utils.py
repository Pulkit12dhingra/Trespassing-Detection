import unittest

from camera_utils import read_camera_frame


class FakeCapture:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def read(self):
        self.calls += 1
        return self.result


class ReadCameraFrameTests(unittest.TestCase):
    def test_returns_frame_when_capture_succeeds(self):
        frame = object()
        capture = FakeCapture((True, frame))
        self.assertIs(read_camera_frame(capture), frame)
        self.assertEqual(capture.calls, 1)

    def test_returns_none_when_capture_fails(self):
        capture = FakeCapture((False, object()))
        self.assertIsNone(read_camera_frame(capture))

    def test_returns_none_when_frame_is_missing(self):
        capture = FakeCapture((True, None))
        self.assertIsNone(read_camera_frame(capture))

    def test_returns_none_for_malformed_capture_result(self):
        capture = FakeCapture(None)
        self.assertIsNone(read_camera_frame(capture))


if __name__ == "__main__":
    unittest.main()
