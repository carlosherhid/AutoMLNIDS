"""C literals shared by the exporters of the firmware headers."""
import math


def c_float(value):
    """A C float literal that reads back as exactly the same float32: nine significant digits round-trip a float32 (a fixed number of decimals does not,
    for the small weights), and an integer gets '.0' because `1f` is not a valid literal."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{value!r} cannot be written as a C float literal')
    text = f'{number:.9g}'
    if '.' not in text and 'e' not in text:
        text += '.0'
    return text + 'f'
