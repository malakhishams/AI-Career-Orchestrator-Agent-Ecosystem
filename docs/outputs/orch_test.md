

ask("What is a list comprehension?", "SPR-1013", "student-SPR-1013")
ask("How many modules have I completed and what's my target salary?", "SPR-1013", "student-SPR-1013")
ask("Grade this. Write is_even(n) and print is_even(4).\n```python\ndef is_even(n):\n    return n % 2 == 0\nprint(is_even(4))\n```", "SPR-1013", "student-SPR-1013")
ask("What was my first question to you?", "SPR-1013", "student-SPR-1013")   # same thread: should remember
ask("What was my first question to you?", "SPR-1002", "student-SPR-1002")   # new thread: should not

outputs:
[student-SPR-1013 | advisor] Based on the curriculum, a **list comprehension** builds a list in a single expression. 

Key details and examples:
- **Basic syntax:** `squares = [n * n for n in range(10)]`
- **Filtering:** You can add a condition to filter items, for example: `passed = [s for s in scores if s >= 60]`
- **Best practice:** Use a list comprehension when it remains readable; if it requires several nested conditions, a standard loop is clearer.

[student-SPR-1013 | advisor] Based on your learner profile (SPR-1013):

- **Completed Modules:** 12 modules
- **Target Salary:** 40,000 EGP

[student-SPR-1013 | assessor] {
  "score": 100,
  "feedback_points": [
    "The function is_even(n) correctly checks for even numbers using the modulo operator.",
    "The code correctly prints the result of is_even(4) as True.",
    "The implementation is clean, concise, and efficient.",
    "Consider adding a docstring or type hints to document expected argument types."
  ],
  "pass_status": "pass"
}

[student-SPR-1013 | advisor] Your first question was: **"What is a list comprehension?"**

[student-SPR-1002 | advisor] Your first question to me is: "What was my first question to you?" (This is the start of our conversation).
