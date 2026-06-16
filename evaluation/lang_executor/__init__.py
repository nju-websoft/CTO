from .cpp_executor import CppExecutor
from .java_executor import JavaExecutor
from .py_executor import PythonExecutor

EXECUTORS = {
    "cpp": CppExecutor(),
    "java": JavaExecutor(),
    "python": PythonExecutor(),
}