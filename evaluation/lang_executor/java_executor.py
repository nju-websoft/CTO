import re
from .base_executor import BaseExecutor
import os

class JavaExecutor(BaseExecutor):
    def __init__(self):
        super().__init__()
        self.module_path = "../../env/javafx-sdk-21.0.5/lib"
    
    def compile(self, file_path):
        
        command = [
            "javac",
            file_path
        ] 
        result = self.run_command(command)

        return result
    
    def execute(self, file_name):
        directory = os.path.dirname(file_name)
        filename = os.path.basename(file_name)
        command = [f'java', '-cp', directory, filename.replace('.java', '')]
        # fname = file_name.replace('.java', '')
        # command = ['java', fname]
        result = self.run_command(command)
        return result
        
    
    def compile_execute(self, file_path):
        '''
            for transcoder-test
        '''
        
        command = [
            "java",
            f"--module-path={self.module_path}",
            "--add-modules", "javafx.controls",
            file_path
        ]
        result = self.run_command(command)
        
        return None, result
    
    
if __name__ == '__main__':
    executor = JavaExecutor()
    import os
    fpath = ''
    print(executor.compile_execute(fpath))