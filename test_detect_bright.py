"""Behavior checks for failure cases relevant to tiny bright targets."""
import unittest

import numpy as np

from detect_bright import Config, detect, letterbox, source_box


class DetectorTests(unittest.TestCase):
    def test_empty_frame_and_hot_pixel_are_rejected(self):
        image = np.zeros((20, 20), np.uint8)
        self.assertEqual(detect(image)[0], [])
        image[5, 5] = 255
        self.assertEqual(detect(image)[0], [])

    def test_low_edges_and_real_pixel_box(self):
        image = np.zeros((20, 20), np.uint8)
        image[5:8, 5:10] = 130
        image[6, 7:9] = 200
        regions, mask = detect(image)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox_xyxy"], [5, 5, 9, 7])
        self.assertEqual(regions[0]["area"], 15)
        self.assertEqual(regions[0]["strong_count"], 2)
        self.assertEqual(np.count_nonzero(mask), 15)

    def test_two_targets_and_brightest_selection(self):
        image = np.zeros((20, 20), np.uint8)
        image[2:4, 2:4] = 200
        image[13:15, 13:15] = 230
        self.assertEqual(len(detect(image)[0]), 2)
        regions, mask = detect(image, Config(select="brightest"))
        self.assertEqual(regions[0]["bbox_xyxy"], [13, 13, 14, 14])
        self.assertEqual(np.count_nonzero(mask), 4)

    def test_eight_connected_diagonal(self):
        image = np.zeros((20, 20), np.uint8)
        for p in range(5, 9):
            image[p, p] = 220
        regions, _ = detect(image, Config(close_size=0))
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["area"], 4)

    def test_closing_connects_but_does_not_inflate_area(self):
        image = np.zeros((20, 20), np.uint8)
        image[5:7, 5:7] = 200
        image[5:7, 8:10] = 200
        regions, mask = detect(image, Config(close_size=3))
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["bbox_xyxy"], [5, 5, 9, 6])
        self.assertEqual(regions[0]["area"], 8)
        self.assertEqual(np.count_nonzero(mask), 8)
        self.assertEqual(len(detect(image, Config(close_size=0))[0]), 2)

    def test_weak_cloud_and_one_hot_pixel_do_not_pass(self):
        image = np.full((20, 20), 130, np.uint8)
        image[5, 5] = 255
        self.assertEqual(detect(image)[0], [])

    def test_non_contiguous_stride_and_frame_edge(self):
        storage = np.zeros((20, 31), np.uint8)
        image = storage[:, :20]
        image[:2, :2] = 200
        self.assertFalse(image.flags.c_contiguous)
        regions, _ = detect(image)
        self.assertEqual(regions[0]["bbox_xyxy"], [0, 0, 1, 1])

    def test_threshold_boundary_is_inclusive(self):
        image = np.zeros((20, 20), np.uint8)
        image[4:6, 4:6] = 180
        regions, _ = detect(image, Config(low=180, high=180))
        self.assertEqual(regions[0]["area"], 4)

    def test_letterbox_mapping(self):
        frame, transform = letterbox(np.full((100, 200), 42, np.uint8))
        self.assertEqual(frame.shape, (640, 640))
        self.assertEqual(transform["offset_y"], 160)
        self.assertEqual(source_box([0, 160, 639, 479], transform), [0, 0, 199, 99])

    def test_invalid_configuration_and_bit_depth(self):
        with self.assertRaises(ValueError):
            detect(np.zeros((5, 5), np.uint16))
        with self.assertRaises(ValueError):
            detect(np.zeros((5, 5), np.uint8), Config(low=200, high=180))


if __name__ == "__main__":
    unittest.main()
