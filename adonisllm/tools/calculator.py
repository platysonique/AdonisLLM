"""The starter tool: a calculator."""
from adonisllm.brain.modeltest_extra import calculate

TAGS = ["basics"]


def calculator(expression: str) -> dict:
    """Exact arithmetic: + - * / ( ) and ^ for powers. N% means N/100. round(x), round(x, 2), floor(x),
    ceil(x), int(x), max(a, b) and min(a, b) work too.

    expression: the sum, for example (12*3.5)+4
    """
    return {"expression": expression, "result": calculate(expression)}
