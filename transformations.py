import numpy as np


def scaling_matrix(sx, sy):
    return np.array([
        [sx, 0],
        [0, sy]
    ])


def rotation_matrix(angle):
    theta = np.radians(angle)

    return np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])


def reflection_matrix(axis):
    if axis == "x":
        return np.array([
            [1, 0],
            [0, -1]
        ])

    elif axis == "y":
        return np.array([
            [-1, 0],
            [0, 1]
        ])

    elif axis == "origin":
        return np.array([
            [-1, 0],
            [0, -1]
        ])

    else:
        raise ValueError("Invalid reflection axis")


def shearing_matrix(shx, shy):
    return np.array([
        [1, shx],
        [shy, 1]
    ])


def transform_points(points, matrix):
    points = np.array(points)
    return (matrix @ points.T).T


if __name__ == "__main__":
    points = [[2, 3], [4, 5]]

    matrix = shearing_matrix(1, 0)
    result = transform_points(points, matrix)

    print("Original Points:")
    print(points)

    print("\nShearing Matrix:")
    print(matrix)

    print("\nTransformed Points:")
    print(result)
