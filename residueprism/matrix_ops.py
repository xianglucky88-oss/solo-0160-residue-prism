"""Sparse forward and transpose matrix products."""

from .numbers import stable_sum, vector


def matvec(matrix, direction):
    values = vector(direction, matrix.columns, 'column direction')
    return tuple(stable_sum((value * values[column] for column, value in matrix.entries(row)),
                            f'row product {row}') for row in range(matrix.rows))


def rmatvec(matrix, cotangent):
    values = vector(cotangent, matrix.rows, 'row cotangent')
    terms = [[] for _ in range(matrix.columns)]
    for row, weight in enumerate(values):
        for col, value in matrix.entries(row):
            terms[col].append(weight * value)
    return tuple(stable_sum(group, f'column product {column}') for column, group in enumerate(terms))
