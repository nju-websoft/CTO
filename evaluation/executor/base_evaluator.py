from evaluation.lang_executor import JavaExecutor, CppExecutor, PythonExecutor

import os
import shutil

from dataclasses import dataclass

@dataclass
class Sample:
    origin: str = '' # generated code
    code: str = '' # processed code to be write into file
    language_type: str = ''
    file_name: str = ''
    main_class: str = None
    
file_suffix = {
    'cpp': '.cpp',
    'python': '.py',
    'java': '.java'
}

class BaseEvaluator():
    def __init__(self, tgt_lang, tmp_dir):
        self.tgt_lang = tgt_lang
        if self.tgt_lang == 'cpp':
            self.executor = CppExecutor()
        elif self.tgt_lang == 'java':
            self.executor = JavaExecutor()
        elif self.tgt_lang == 'python':
            self.executor = PythonExecutor()
        
        self.tmp_dir = tmp_dir
        self.dataset = '' # choose from 'xlcost', 'transcoder'
    
    def check_correctness(self, sample):
        previous_dir = os.getcwd()
        
        sample_file_name = os.path.join(self.tmp_dir, sample.main_class+file_suffix[sample.lang])
        with open(sample_file_name, 'w') as f:
            f.write(sample.code)
        
        os.chdir(self.tmp_dir)
        
        if self.dataset == 'transcoder':
            compile_info, execution_info =  self.executor.compile_execute(sample_file_name)
            execution_result = self.executor.parse_exec_info_for_transcoder(compile_info, execution_info)
        else:
            compile_info = self.executor.compile(sample_file_name)
            execution_info = self.executor.execute(sample_file_name)
            execution_result = self.executor.parse_exec_info(compile_info, execution_info)
        
        os.chdir(previous_dir)
        shutil.rmtree(sample_file_name)
        return execution_result