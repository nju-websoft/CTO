import os

class BaseDataset():
    def __init__(self):
        self.test_dataset_encoder = None
        self.test_dataset_decoder = None
        self.test_script = {}
        self.ground_truth = {}
        self.generations = {}
        self.src_lang = None
        self.tgt_lang = None
        self.temp_dir = '../evaluation/temp'
        self.executor = None
        
    def dataset_test_reader(self, src_lang, tgt_lang):
        raise NotImplementedError
    
    