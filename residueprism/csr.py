"""Immutable compressed-row storage with stable structural entries."""

from dataclasses import dataclass

from .errors import ModelError
from .numbers import scalar


@dataclass(frozen=True, slots=True)
class CSR:
    rows: int
    columns: int
    row_ptr: tuple[int, ...]
    column_index: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self):
        if any(type(size) is not int or size < 0 for size in (self.rows, self.columns)):
            raise ModelError('invalid CSR shape')
        offsets = tuple(self.row_ptr)
        indices = tuple(self.column_index)
        values = tuple(scalar(value, 'matrix entry') for value in self.values)
        if (len(offsets) != self.rows + 1 or any(type(x) is not int for x in offsets)
                or offsets[0] != 0 or offsets[-1] != len(indices) or len(indices) != len(values)
                or any(a > b for a, b in zip(offsets, offsets[1:]))):
            raise ModelError('inconsistent CSR offsets')
        for first, stop in zip(offsets, offsets[1:]):
            row = indices[first:stop]
            if any(type(col) is not int or not 0 <= col < self.columns for col in row):
                raise ModelError('column outside CSR shape')
            if any(a >= b for a, b in zip(row, row[1:])):
                raise ModelError('CSR rows require ascending distinct columns')
        object.__setattr__(self, 'row_ptr', offsets)
        object.__setattr__(self, 'column_index', indices)
        object.__setattr__(self, 'values', values)

    def entries(self, row):
        if type(row) is not int or not 0 <= row < self.rows:
            raise ModelError('CSR row outside shape')
        start, stop = self.row_ptr[row:row+2]
        for index in range(start, stop):
            yield self.column_index[index], self.values[index]
