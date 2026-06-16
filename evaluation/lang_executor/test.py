from java_executor import JavaExecutor
from cpp_executor import CppExecutor
from py_executor import PythonExecutor
import os

if __name__ == '__main__':
    executor = CppExecutor()
    file_path = './testcpp_mbxp.cpp'
    compile_info = executor.compile(file_path)
        
    execution_info = executor.execute(file_path)
    
    result = executor.parse_exec_info(compile_info, execution_info)
    print(result)
    assert 0
    
    previous_dir = os.getcwd()
    test_dir = './tests/java'
    os.chdir(test_dir)
    for suffix in ['wa', 'ce', 'passed']:
        file_path = f'testjava_{suffix}.java'
        compile_info = executor.compile(file_path)
        
        execution_info = executor.execute(file_path)
        
        result = executor.parse_exec_info(compile_info, execution_info)
        print(result)
        
    
    os.chdir(previous_dir)
