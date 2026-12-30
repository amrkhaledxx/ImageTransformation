import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

from transformations import (
    scaling_matrix,
    rotation_matrix,
    reflection_matrix,
    shearing_matrix
)


def transform_image(image, matrix):
    image = image.convert("RGB")
    width, height = image.size

    coordinate_system = np.array([
        [1, 0],
        [0, -1]
    ])

    matrix = coordinate_system @ matrix @ coordinate_system

    corners = np.array([
        [0, 0],
        [width, 0],
        [0, height],
        [width, height]
    ])

    transformed_corners = (matrix @ corners.T).T

    min_coords = transformed_corners.min(axis=0)
    max_coords = transformed_corners.max(axis=0)

    new_width, new_height = np.ceil(
        np.round(max_coords - min_coords, 10)
    ).astype(int)

    inverse_matrix = np.linalg.inv(matrix)
    offset = inverse_matrix @ min_coords

    a, b = inverse_matrix[0]
    d, e = inverse_matrix[1]
    c, f = offset

    return image.transform(
        (int(new_width), int(new_height)),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(25, 25, 25)
    )


if __name__ == "__main__":

    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    image = Image.new("RGB", (320, 200), "white")
    draw = ImageDraw.Draw(image)

    draw.rectangle((20, 20, 150, 170), fill="royalblue")
    draw.ellipse((180, 30, 290, 140), fill="orange")
    draw.polygon([(180, 180), (290, 180), (240, 145)], fill="green")
    draw.text((35, 85), "Linear Algebra", fill="white")

    image.save(output_folder / "original.png")

    operations = {
        "scaled": scaling_matrix(2, 2),
        "rotated": rotation_matrix(90),
        "reflected": reflection_matrix("y"),
        "sheared": shearing_matrix(0.5, 0)
    }

    for name, matrix in operations.items():
        result = transform_image(image, matrix)
        result.save(output_folder / f"{name}.png")
        print(f"{name}: {result.size} - SUCCESS")

    print("\nAll images generated successfully!")
