from .utils import stream_jsonl, processors, BaseProcessor, JavaProcessor, IMPORT_HELPER, FILE_SUFFIX
from evaluation.executor.base_evaluator import Sample
from dataset.base_dataset import BaseDataset
import os
from evaluation.lang_executor import EXECUTORS

class TransCoder(BaseDataset):
    def __init__(self):
        super().__init__()
        self.dataset_path = "../data/transcoder-test"
        
    def dataset_test_reader(self, src_lang, tgt_lang):
        self.test_dataset_encoder = {line['id']: line[src_lang] for line in stream_jsonl(os.path.join(self.dataset_path, 'testable_samples.jsonl'))}
        self.ground_truth = {line['id']: line[tgt_lang] for line in stream_jsonl(os.path.join(self.dataset_path, 'testable_samples.jsonl'))}
        
        test_script_fpath = os.path.join(self.dataset_path, 'transcoder_evaluation_gfg', tgt_lang)
        self.test_script = {}
        for file_name in os.listdir(test_script_fpath):
            with open(os.path.join(test_script_fpath, file_name), 'r') as f:
                script = f.read()
            self.test_script[file_name.split('.')[0]] = script
        
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        try:
            self.src_processor = processors[src_lang]
            self.tgt_processor = processors[tgt_lang]
        except:
            pass
        self.executor = EXECUTORS[tgt_lang]
    
    def prepare_generation_samples(self, fpath):
        '''
            Format: {
                'id':
                'generation':
            }
        '''

        self.generations = {line['id']: line['generation'] for line in stream_jsonl(fpath)}
        samples = {}
        processor = None
        for id, generation in self.generations.items():
            # prepare samples
            src_code_lines = BaseProcessor.to_src_lines(self.test_dataset_encoder[id])
            src_ast = self.src_processor.parse_ast(src_code_lines)
            function_name = self.src_processor.get_function_name(src_ast, src_code_lines)
            
            tgt_code_lines = BaseProcessor.to_src_lines(generation)
            tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
            function_body = self.tgt_processor.get_function_body(tgt_ast, tgt_code_lines, function_name)
            if not function_body:
                function_body = generation
            # convert function body to test script
            if id in self.test_script:
                test_script_for_generation = self.test_script[id]
                
                if self.tgt_lang == 'python':
                    test_script_for_generation = test_script_for_generation.replace('#TOFILL', function_body)
                elif self.tgt_lang == 'java' or self.tgt_lang == 'cpp':
                    test_script_for_generation = test_script_for_generation.replace('//TOFILL', function_body)

                test_script_for_generation = test_script_for_generation.replace("f_filled", function_name)
                
            else:
                continue

            # process import
            for s in IMPORT_HELPER[self.tgt_lang]:
                if s not in test_script_for_generation:
                    test_script_for_generation = s + "\n" + test_script_for_generation
            
            main_class = None
            if isinstance(self.tgt_processor, JavaProcessor):
                main_class = self.tgt_processor.get_class_name(tgt_ast, tgt_code_lines)
            
            sample = Sample(
                origin=generation, 
                code=test_script_for_generation, 
                language_type=self.tgt_lang, 
                file_name=main_class+FILE_SUFFIX[self.tgt_lang] if main_class else id+FILE_SUFFIX[self.tgt_lang], 
                main_class=main_class)
            samples[id] = sample
        return samples
    
    
    def compute_ca(self, samples):
        previous_dir = os.getcwd()
        os.chdir(self.temp_dir)
        results = []
        for id, sample in samples.items():
            with open(sample.file_name, 'w') as f:
                f.write(sample.code)
            
            compile_info, execution_info = self.executor.compile_execute(sample.file_name)

            # execution_info = self.executor.execute(sample.file_name)
            result = self.executor.parse_exec_info_for_transcoder(compile_info, execution_info)
            results.append({
                'id': id,
                'result': result
                })

            os.remove(sample.file_name)
            exec_filename = 'test'
            if self.tgt_lang == 'java':
                exec_filename = sample.file_name.replace('.java', '.class')
                
            if self.tgt_lang == 'cpp':
                exec_filename = sample.file_name.replace('.cpp', '')
            
            if self.tgt_lang == 'python':
                exec_filename = sample.file_name.replace('.py', '.pyc')
            
            if os.path.exists(exec_filename):
                os.remove(exec_filename)
        
        os.chdir(previous_dir)
        
        return results