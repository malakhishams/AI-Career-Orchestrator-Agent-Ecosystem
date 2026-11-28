from src.tools.code_repl import execute_student_code

tests = {
    "good":     "print(sum(range(10)))",
    "bug":      "print(1/0)",
    "syntax":   "def f(:\n  pass",
    "loop":     "while True: pass",
    "env leak": "import os; print(os.environ.get('GEMINI_API_KEY'))",
}
for name, code in tests.items():
    print(name, "->", execute_student_code.invoke(code))