from .utils import stream_jsonl, processors, BaseProcessor, JavaProcessor, IMPORT_HELPER, FILE_SUFFIX
import os
from evaluation.executor.base_evaluator import Sample
from dataset.base_dataset import BaseDataset
from evaluation.lang_executor import EXECUTORS
import re
# import codebleu


class HumanEvalX(BaseDataset):
    def __init__(self):
        super().__init__()
        self.dataset_path = "../data/humanevalx"
        
    def get_encoder_body(self, code):
        src_code_lines = BaseProcessor.to_src_lines(code)
        src_ast = self.src_processor.parse_ast(src_code_lines)
        function_name = self.src_processor.get_function_name(src_ast, src_code_lines)
        function_body = self.src_processor.get_function_body(src_ast, src_code_lines, function_name)
        return function_body

    def dataset_test_reader(self, src_lang, tgt_lang):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        try:
            self.src_processor = processors[src_lang]
            self.tgt_processor = processors[tgt_lang]
        except:
            pass
        self.executor = EXECUTORS[tgt_lang]
        self.gt_function_body = {}
        
        dataset_fpath = os.path.join(self.dataset_path, src_lang, "humaneval.jsonl")

        # self.test_dataset_encoder = {line['task_id'].split('/')[1]: self.get_encoder_body(line['declaration']+line['canonical_solution']) for line in stream_jsonl(dataset_fpath)}
        self.test_dataset_encoder = {line['task_id'].split('/')[1]: line['declaration']+line['canonical_solution'] for line in stream_jsonl(dataset_fpath)}

        tgt_dataset_fpath = os.path.join(self.dataset_path, tgt_lang, "humaneval.jsonl")       
        # self.test_dataset_decoder = {line['task_id'].split('/')[1]: line['declaration']  for line in stream_jsonl(tgt_dataset_fpath)}
        self.test_dataset_decoder = {}
        for line in stream_jsonl(tgt_dataset_fpath):
            self.test_dataset_decoder[line['task_id'].split('/')[1]] = line['declaration']
            self.test_script[line['task_id'].split('/')[1]] = line['test']
            self.ground_truth[line['task_id'].split('/')[1]] = line['declaration'] + line['canonical_solution']
            
            self.gt_function_body[line['task_id'].split('/')[1]] = line['declaration'].split('\n')[-2] + '\n' + line['canonical_solution']
        # self.test_dataset_decoder = None
        
    def prepare_generation_samples_transcoder(self, fpath):

        self.generations = {line['id']: line['generation'] for line in stream_jsonl(fpath)}
        samples = {}
        
        for id, generation in self.generations.items():
            # prepare samples
            src_code_lines = BaseProcessor.to_src_lines(self.ground_truth[id])
            src_ast = self.tgt_processor.parse_ast(src_code_lines)
            function_name = self.tgt_processor.get_function_name(src_ast, src_code_lines)
            
            tgt_code_lines = BaseProcessor.to_src_lines(generation)
            tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
            function_body = self.tgt_processor.get_function_body(tgt_ast, tgt_code_lines, function_name)
            
            prompt = self.test_dataset_decoder[id].split('\n')
            prompt = '\n'.join(prompt[:-2])
            # print(generation)

            try:
                function_body = prompt + '\n' + function_body
            except:
                function_body = generation
            test_string = self.test_script[id]
            test_set_up = ""
            for s in IMPORT_HELPER[self.tgt_lang]:
                if s not in function_body:
                    test_set_up += s + "\n"
            
            if self.tgt_lang == 'java':
                test_script_for_generation = test_set_up + "\n" + function_body + "\n}\n" + test_string
            
            else:
                test_script_for_generation = test_set_up + '\n' + function_body + "\n" + test_string
            
            main_class = None
            if isinstance(self.tgt_processor, JavaProcessor):
                # main_class = self.tgt_processor.get_class_name(tgt_ast, tgt_code_lines)
                main_class = 'Main'
            
            sample = Sample(
                origin=generation, 
                code=test_script_for_generation, 
                language_type=self.tgt_lang, 
                file_name=main_class+FILE_SUFFIX[self.tgt_lang] if main_class else id+FILE_SUFFIX[self.tgt_lang], 
                main_class=main_class)
            samples[id] = sample

        return samples

    def prepare_generation_samples(self, fpath):
        '''
            写入文件的格式为: {
                'id':
                'generation':
            }
        '''

        self.generations = {line['id']: line['generation'] for line in stream_jsonl(fpath)}
        samples = {}
        processor = None
        if 'VIM-PT' in fpath:
            # need detokenize
            processor = processors[self.tgt_lang]
            NEWLINE_TOK = "NEW_LINE"
            
        for id, generation in self.generations.items():
            generation = re.sub(r"@[^@>]*?>", "", generation).strip()
            generation = re.sub(r"@[^@)]*?\)", "", generation).strip()
            if 'VIM-PT' in fpath:
                # need detokenize
                generation = processor.detokenize_code(generation)
                generation = processor.detokenize_code(generation)
            if 'transcoderst' in fpath or 'transcoder_results' in fpath:
                import_statements = ["#include <stdlib.h> ", "#include <math.h> ", "#include <algorithm> " ]
                for stat in import_statements:
                    generation = generation.replace(stat, "")
            
            # prepare samples
            src_code_lines = BaseProcessor.to_src_lines(self.ground_truth[id])
            src_ast = self.tgt_processor.parse_ast(src_code_lines)
            function_name = self.tgt_processor.get_function_name(src_ast, src_code_lines)
            
            tgt_code_lines = BaseProcessor.to_src_lines(generation)
            tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
            function_body = self.tgt_processor.get_function_body(tgt_ast, tgt_code_lines, function_name)
            
            prompt = self.test_dataset_decoder[id].split('\n')
            prompt = '\n'.join(prompt[:-2])
            

            try:
                function_body = prompt + '\n' + function_body
            except:
                
                function_body = generation
                # function_body = function_body[:-1]
                # print(function_body)
                # assert 0
            test_string = self.test_script[id]
            test_set_up = ""
            for s in IMPORT_HELPER[self.tgt_lang]:
                if s not in function_body:
                    test_set_up += s + "\n"
            
            if self.tgt_lang == 'java':
                test_script_for_generation = test_set_up + "\n" + function_body + "\n}\n" + test_string
            
            else:
                test_script_for_generation = test_set_up + '\n' + function_body + "\n" + test_string
            
            # print(test_script_for_generation)
            # print('----------')

            main_class = None
            if isinstance(self.tgt_processor, JavaProcessor):
                # main_class = self.tgt_processor.get_class_name(tgt_ast, tgt_code_lines)
                main_class = 'Main'
            
            # print(test_script_for_generation)
            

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
            
            compile_info = self.executor.compile(sample.file_name)
            if compile_info.returncode == 0:
                execution_info = self.executor.execute(sample.file_name)
            else:
                execution_info = None
            result = self.executor.parse_exec_info(compile_info, execution_info)
            results.append({
                'id': id,
                'result': result
                })
                        
            try:
                os.remove(sample.file_name)
            except FileNotFoundError:
                print(f"File {sample.file_name} Not exists.")
            
            exec_file = ''
            if self.tgt_lang == 'java':
                exec_file = sample.file_name.replace('.java', '.class')
            if self.tgt_lang == 'cpp':
                exec_file = sample.file_name.replace('.cpp', '')
            if os.path.exists(exec_file):
                os.remove(exec_file)
        
        os.chdir(previous_dir)
        return results

    def compute_codebleu(self, fpath):
        self.generations = {line['id']: line['generation'] for line in stream_jsonl(fpath)}
        samples = {}
        print(fpath)
        gts = []
        gens = []
        for id, generation in self.generations.items():
            generation = re.sub(r"@[^@>]*?>", "", generation).strip()
            generation = re.sub(r"@[^@)]*?\)", "", generation).strip()
            
            # prepare samples
            src_code_lines = BaseProcessor.to_src_lines(self.ground_truth[id])
            src_ast = self.tgt_processor.parse_ast(src_code_lines)
            function_name = self.tgt_processor.get_function_name(src_ast, src_code_lines)
            
            tgt_code_lines = BaseProcessor.to_src_lines(generation)
            tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
            function_body = self.tgt_processor.get_function_body(tgt_ast, tgt_code_lines, function_name)
            
            tgt_code_lines_gt = BaseProcessor.to_src_lines(self.ground_truth[id])
            gt_tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines_gt)
            gt_function_body = self.tgt_processor.get_function_body(gt_tgt_ast, tgt_code_lines_gt, function_name)

            # print(gt_function_body)
            # print('----------')
            # print(function_body)
            gts.append(gt_function_body)
            gens.append(function_body)
        codebleu_score = codebleu.calc_codebleu(references=[gt_function_body], predictions=[function_body], lang=self.tgt_lang)
        print(codebleu_score)

    def compare(self, fpath1, fpath2):
        self.generations1 = {line['id']: line['generation'] for line in stream_jsonl(fpath1)}
        self.generations2 = {line['id']: line['generation'] for line in stream_jsonl(fpath2)}
        samples = {}

        gens1 = []
        gts = []
        for id, generation in self.generations1.items():
            generation = re.sub(r"@[^@>]*?>", "", generation).strip()
            generation = re.sub(r"@[^@)]*?\)", "", generation).strip()
            
            # prepare samples
            src_code_lines = BaseProcessor.to_src_lines(self.ground_truth[id])
            src_ast = self.tgt_processor.parse_ast(src_code_lines)
            function_name = self.tgt_processor.get_function_name(src_ast, src_code_lines)
            
            tgt_code_lines = BaseProcessor.to_src_lines(generation)
            tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
            function_body = self.tgt_processor.get_function_body(tgt_ast, tgt_code_lines, function_name)
            
            tgt_code_lines_gt = BaseProcessor.to_src_lines(self.ground_truth[id])
            gt_tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines_gt)
            gt_function_body = self.tgt_processor.get_function_body(gt_tgt_ast, tgt_code_lines_gt, function_name)
            
            if function_body is None:
                headers = self.ground_truth[id].replace(gt_function_body, '')
                function_body = generation.replace(headers.strip(), '')
            gens1.append(function_body)
            gts.append(gt_function_body)
        
        gens2 = []
        for id, generation in self.generations2.items():
            generation = re.sub(r"@[^@>]*?>", "", generation).strip()
            generation = re.sub(r"@[^@)]*?\)", "", generation).strip()
            
            # prepare samples
            src_code_lines = BaseProcessor.to_src_lines(self.ground_truth[id])
            src_ast = self.tgt_processor.parse_ast(src_code_lines)
            function_name = self.tgt_processor.get_function_name(src_ast, src_code_lines)
            
            tgt_code_lines = BaseProcessor.to_src_lines(generation)
            tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
            function_body = self.tgt_processor.get_function_body(tgt_ast, tgt_code_lines, function_name)
            if function_body is None:
                headers = self.ground_truth[id].replace(gt_function_body, '')
                function_body = generation.replace(headers.strip(), '')
            gens2.append(function_body)
        
        cnt = 0
        for gen1, gen2 in zip(gens1, gens2):
            if gen1 != gen2:
                cnt += 1
        
        print(cnt)
        print(len(gts))
        codebleu_score = codebleu.calc_codebleu(references=gts, predictions=gens1, lang=self.tgt_lang)
        print(codebleu_score)
        codebleu_score = codebleu.calc_codebleu(references=gts, predictions=gens2, lang=self.tgt_lang)
        print(codebleu_score)