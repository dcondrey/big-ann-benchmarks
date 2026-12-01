import os
import struct


def normalize_cropped_xbin(path, rows, dimensions, source_rows):
    if not (0 < rows <= source_rows and dimensions > 0):
        raise ValueError("invalid cropped training-query shape")
    expected_size = 8 + rows * dimensions * 4
    actual_size = os.path.getsize(path)
    if actual_size != expected_size:
        raise ValueError(f"training-query file has {actual_size} bytes; expected {expected_size}")
    with open(path, "r+b") as file:
        source_count, source_dimensions = struct.unpack("<II", file.read(8))
        if source_dimensions != dimensions or source_count not in (rows, source_rows):
            raise ValueError("training-query file has an unexpected header")
        if source_count != rows:
            file.seek(0)
            file.write(struct.pack("<I", rows))
            file.flush()
            os.fsync(file.fileno())
