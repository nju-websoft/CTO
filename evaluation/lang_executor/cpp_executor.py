from .base_executor import BaseExecutor
import re

class CppExecutor(BaseExecutor):
    def __init__(self):
        super().__init__()

    def compile(self, file_path):
        command = [
            "g++", 
            file_path, 
            "-o", 
            file_path.replace('.cpp', '')
        ]
        
        compile_result = self.run_command(command)
        return compile_result

    def execute(self, file_path):
        command = [
            f"./{file_path.replace('.cpp', '')}"
        ]
        
        result = self.run_command(command)
        return result
    
    def compile_execute(self, file_path):
        command = [
            "g++", 
            file_path, 
            "-o", 
            file_path.replace('.cpp', '')
        ]
        
        compile_result = self.run_command(command)
        
        if compile_result.returncode != 0:
            return compile_result, None

        
        command = [
            f"./{file_path.replace('.cpp', '')}"
        ]

        result = self.run_command(command)
        
        return compile_result, result
        

if __name__ == '__main__':
    executor = CppExecutor()
    import os
    basedir = ''
    dirs = os.listdir(basedir)
    for dir in dirs:
        fpath = os.path.join(basedir, dir, 'sample_0.cpp')
        print(executor.compile_execute(fpath))
    