from trainer.generation import main
from trainer.generation_llama import llama_main

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--dataset_name', type=str, default=None)
    parser.add_argument('--src_lang', type=str, default=None)
    parser.add_argument('--tgt_lang', type=str, default=None)
    parser.add_argument('--sample_k', type=int, default=1)
    parser.add_argument('--save_path', type=str, default=None)
    args = parser.parse_args()
    llama_main(args.model_path, args.dataset_name, args.src_lang, args.tgt_lang, args.sample_k, args.save_path)
    