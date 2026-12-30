"""Split a monochrome image into rows and columns of character cells."""


def tiles(field, rows, cols):
    height, width = field.shape
    return field.reshape(rows, height // rows, cols, width // cols).transpose(0, 2, 1, 3)
