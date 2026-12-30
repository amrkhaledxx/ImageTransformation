import unittest
import numpy as np
from PIL import Image

from transformations import (
    scaling_matrix,
    rotation_matrix,
    reflection_matrix,
    shearing_matrix,
    transform_points
)

from image_processor import transform_image


class TransformationTests(unittest.TestCase):

    def setUp(self):
        self.image = Image.new("RGB", (320, 200), "white")

    def test_scaling(self):
        matrix = scaling_matrix(2, 2)
        result = transform_image(self.image, matrix)
        self.assertEqual(result.size, (640, 400))

    def test_rotation(self):
        matrix = rotation_matrix(90)
        result = transform_image(self.image, matrix)
        self.assertEqual(result.size, (200, 320))

    def test_reflection_x(self):
        matrix = reflection_matrix("x")
        result = transform_points([[2, 3]], matrix)
        np.testing.assert_array_equal(result, [[2, -3]])

    def test_reflection_y(self):
        matrix = reflection_matrix("y")
        result = transform_points([[2, 3]], matrix)
        np.testing.assert_array_equal(result, [[-2, 3]])

    def test_reflection_origin(self):
        matrix = reflection_matrix("origin")
        result = transform_points([[2, 3]], matrix)
        np.testing.assert_array_equal(result, [[-2, -3]])

    def test_shearing(self):
        matrix = shearing_matrix(0.5, 0)
        result = transform_image(self.image, matrix)
        self.assertEqual(result.size, (420, 200))

    def test_matrix_multiplication(self):
        matrix = scaling_matrix(2, 3)
        result = transform_points([[2, 3]], matrix)
        np.testing.assert_array_equal(result, [[4, 9]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
