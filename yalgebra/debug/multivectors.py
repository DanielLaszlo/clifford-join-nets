from torch import Tensor
import re


def print_multivector(mv: Tensor, blade_names: list[str]):
    """
    WARN: This function is quite inefficient, use it for debugging only
    """
    assert mv.shape[-1] == len(blade_names)

    tensor_str = repr(mv)
    positions = [match.start() for match in re.finditer(", ", tensor_str)]

    distances = [positions[i + 1] - positions[i] for i in range(len(positions) - 1)]
    tensor_column_width = min(distances)

    header_column_width = (
        max(len(n) for n in blade_names) + 2
    )  # +1 for an extra space around the names and +1 for the comma

    if header_column_width > tensor_column_width:
        adjustment = header_column_width - tensor_column_width
        adjusted_tensor_str = tensor_str.replace(", ", ", ".ljust(2 + adjustment))
        column_width = header_column_width
    else:
        adjusted_tensor_str = tensor_str
        column_width = tensor_column_width

    padding = " " * (positions[0] - column_width + 1)

    header = padding + ",".join(f"{name:>{column_width - 1}}" for name in blade_names)

    print(f"{header}")
    print(f"{adjusted_tensor_str}")
