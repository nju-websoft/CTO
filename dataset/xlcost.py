from .utils import UPPER_TO_LOWER, LOWER_TO_UPPER, stream_jsonl, processors, IMPORT_HELPER, write_jsonl, FILE_SUFFIX, BaseProcessor
import os
from dataset.base_dataset import BaseDataset
from evaluation.executor.base_evaluator import Sample

import random
from evaluation.lang_executor import EXECUTORS
from concurrent.futures import ThreadPoolExecutor
import shutil
from tqdm import tqdm
import Levenshtein

class XLCost(BaseDataset):
    def __init__(self):
        super().__init__()
        self.dataset_path = '../data/xlcost'
        self.train_dataset = None
        self.valid_dataset = None

    def dataset_test_reader(self, src_lang, tgt_lang):
        split = LOWER_TO_UPPER[src_lang] + '-' + LOWER_TO_UPPER[tgt_lang]
        dataset_fpath = os.path.join(self.dataset_path, split, 'test.json')
        self.test_dataset_encoder = {id:line['src_code'] for id, line in enumerate(stream_jsonl(dataset_fpath))}
        self.ground_truth = {id:line['tgt_code'] for id, line in enumerate(stream_jsonl(dataset_fpath))}
        
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.tgt_processor = processors[tgt_lang]
        self.executor = EXECUTORS[tgt_lang]

    def dataset_train_reader(self, src_lang, tgt_lang):
        split = LOWER_TO_UPPER[src_lang] + '-' + LOWER_TO_UPPER[tgt_lang]
        self.train_dataset_fpath = os.path.join(self.dataset_path, split, 'train.json')
        self.valid_dataset_fpath = os.path.join(self.dataset_path, split, 'val.json')
        
        self.train_dataset = {
            id: line
            for id, line in enumerate(stream_jsonl(self.train_dataset_fpath))
        }
        self.valid_dataset = {
            id: line
            for id, line in enumerate(stream_jsonl(self.valid_dataset_fpath))
        }
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.tgt_processor = processors[tgt_lang]
        self.executor = EXECUTORS[tgt_lang]
    
    def prepare_generation_samples(self, fpath):
        '''
            写入文件的格式为: {
                'id': 
                'generation': [] or ''
            }
        '''
        self.generations = {str(i): line['generation'] for i, line in enumerate(stream_jsonl(fpath))}
        
        # n = 10  # 想抽取的数量
        # random_keys = random.sample(self.generations.keys(), min(len(self.generations), n))
        # self.generations = {key: self.generations[key] for key in random_keys}

        
        samples = {}
        for idx, candidates in self.generations.items():
            if isinstance(candidates, list):
                for idy, candidate in enumerate(candidates):
                    # add import statement
                    
                    import_prefix = ""
                    for s in IMPORT_HELPER[self.tgt_lang]:
                        if s not in candidate:
                            import_prefix = import_prefix + s + '\n'
                    
                    test_script_for_generation = import_prefix + candidate

                    main_class = None
                    if self.tgt_lang == 'java':
                        tgt_code_lines = BaseProcessor.to_src_lines(candidate)
                        tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
                        main_class = self.tgt_processor.get_class_name(tgt_ast, tgt_code_lines)

                    sample = Sample(
                        origin=candidate, 
                        code=test_script_for_generation, 
                        language_type=self.tgt_lang, 
                        file_name=main_class+FILE_SUFFIX[self.tgt_lang] if main_class else idx+'_exec'+FILE_SUFFIX[self.tgt_lang], 
                        main_class=main_class)
                    samples[str(idx)+'-'+str(idy)] = sample
        
        return samples

    def prepare_gt_samples(self):
        samples = {}
        for idx, line in self.train_dataset.items():
            gt = line['tgt_code']
            import_prefix = ""
            for s in IMPORT_HELPER[self.tgt_lang]:
                    if s not in gt:
                        import_prefix = import_prefix + '\n' + s     
            
            tgt_code = import_prefix + '\n' + gt  
            main_class = None
            if self.tgt_lang == 'java':
                tgt_code_lines = BaseProcessor.to_src_lines(tgt_code)
                tgt_ast = self.tgt_processor.parse_ast(tgt_code_lines)
                main_class = self.tgt_processor.get_class_name(tgt_ast, tgt_code_lines)

            sample = Sample(
                origin=gt, 
                code=tgt_code, 
                language_type=self.tgt_lang, 
                file_name=main_class+FILE_SUFFIX[self.tgt_lang] if main_class else str(idx)+FILE_SUFFIX[self.tgt_lang], 
                main_class=main_class)
            samples[str(idx)] = sample

        return samples
    
    def execution_candidates_single(self, id, sample):
        '''
            Single-thread execution of one sample
        '''
        save_dir = os.path.join(self.temp_dir, str(id))
        os.makedirs(save_dir, exist_ok=True)
        sample.file_name = os.path.join(save_dir, sample.file_name)
        try:
            # os.chdir(save_dir)
            with open(sample.file_name, 'w') as f:
                f.write(sample.code)

            compile_info = self.executor.compile(sample.file_name)
            execution_info = None
            
            if compile_info.returncode == 0:
                execution_info = self.executor.execute(sample.file_name)

            result = self.executor.parse_exec_info(compile_info, execution_info)
            
        finally:
            # os.chdir(self.temp_dir)
            shutil.rmtree(save_dir)
        return id, result
    
    
    def execution_candidates(self, samples):
        '''
            Multi-thread execution of samples
        '''

        results = []

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(self.execution_candidates_single, id_sample, sample): id_sample
                for id_sample, sample in samples.items()
            }
            
            for future in tqdm(futures, desc="Processing", unit="task"):
                result = future.result()
                id_sample = futures[future]

                results.append({
                    'id': id_sample,
                    'execution': result[1],
                    'code': samples[id_sample].origin
                })

        return results

    