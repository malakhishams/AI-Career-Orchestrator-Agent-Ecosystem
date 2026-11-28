# Module 1-3: Python Fundamentals
*Sample curriculum document (fictional, written for the Sprints orchestrator project demo).*

## Variables and data types
Python is dynamically typed: a variable gets its type from the value assigned to it. The core types are int, float, str, bool, list, tuple, dict and set. Use `type(x)` to inspect a value and `int()`, `float()` or `str()` to convert between types. Names should be descriptive and written in snake_case, for example `completed_modules`.

## Lists, tuples, dictionaries and sets
A **list** is an ordered, mutable sequence: `scores = [95, 78, 60]`. Use `append`, `extend`, `pop` and slicing (`scores[1:]`). A **tuple** is ordered but immutable, which makes it safe for fixed records such as coordinates. A **dictionary** maps keys to values: `learner = {"id": "SPR-1001", "track": "Backend"}`. Access values with `learner["track"]` or the safe form `learner.get("salary", 0)`, which returns a default instead of raising KeyError. A **set** stores unique items and supports fast membership tests, for example `"Fawry" in employers`.

## Control flow
Use `if`, `elif` and `else` for decisions. A `for` loop iterates over any iterable: `for score in scores:`. A `while` loop repeats until a condition becomes false, so always make sure something inside the loop changes the condition, otherwise it runs forever. Use `break` to exit early and `continue` to skip to the next iteration. `range(n)` generates numbers from 0 to n-1.

## Error handling
Wrap risky code in `try` and `except`. Catch specific exceptions such as `ZeroDivisionError`, `ValueError` or `KeyError` instead of a bare `except:`. Use `finally` for cleanup that must always run, and `raise` to signal a problem. Common beginner errors are SyntaxError (invalid code), NameError (a variable that does not exist), TypeError (wrong type for an operation) and IndexError (list index out of range). Reading the last line of a traceback usually tells you what went wrong, and the lines above it show where.

## Reading and writing files
Use a context manager so files close automatically: `with open("data.txt", encoding="utf-8") as f: text = f.read()`. Use mode `"w"` to write and `"a"` to append. For CSV data, the `pandas` library offers `pd.read_csv("file.csv")`, which returns a DataFrame.
