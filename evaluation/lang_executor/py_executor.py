import re
from .base_executor import BaseExecutor

class PythonExecutor(BaseExecutor):
    def __init__(self):
        super().__init__()
    
    def compile(self, file_path):
        command = ["python", "-m", "py_compile", file_path]
        result = self.run_command(command)
        return result
    
    def execute(self, file_path):
        command = ["python", file_path]
        result = self.run_command(command)
        return result
    
    def compile_execute(self, file_path):
        command = ["python", file_path]
        result = self.run_command(command)
        return None, result