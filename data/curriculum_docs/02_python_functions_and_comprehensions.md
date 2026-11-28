# Module 4-5: Functions, Comprehensions and Clean Code
*Sample curriculum document (fictional, written for the Sprints orchestrator project demo).*

## Defining functions
A function groups reusable logic. Define it with `def`, give parameters clear names, and return a value with `return`:

```python
def is_even(n):
    return n % 2 == 0
```

A function without a `return` statement returns `None`. Default arguments (`def greet(name="learner")`) make parameters optional. Never use a mutable default such as an empty list, because it is shared between calls; use `None` and create the list inside the function.

## Arguments
Positional arguments are matched by order, keyword arguments by name. `*args` collects extra positional arguments into a tuple and `**kwargs` collects extra keyword arguments into a dictionary. Functions should do one job and stay short.

## Docstrings and type hints
Every function should have a docstring that explains what it does, its parameters and what it returns. Type hints such as `def average(scores: list[int]) -> float:` document intent and help editors catch mistakes. Sprints graders reward readable names, docstrings and small functions.

## List comprehensions
A list comprehension builds a list in one expression: `squares = [n * n for n in range(10)]`. Add a condition to filter: `passed = [s for s in scores if s >= 60]`. Dictionary comprehensions work the same way: `{name: len(name) for name in names}`. Use a comprehension when it stays readable; if it needs several nested conditions, a normal loop is clearer.

## Lambda, map and filter
A `lambda` is a small anonymous function, often used as a sort key: `sorted(learners, key=lambda l: l["score"])`. `map` applies a function to every item and `filter` keeps items that satisfy a test, but comprehensions are usually more readable.

## Efficiency basics
Looking up a value in a set or dictionary is much faster than searching a list. Avoid building long strings with `+` in a loop; collect pieces in a list and use `"".join(pieces)`. Measure before optimizing, using the `time` module or `timeit`.

## Testing your code
Write small tests with `assert` statements or pytest, covering normal input, edge cases such as an empty list, and invalid input. Print intermediate values while debugging, then remove them.
