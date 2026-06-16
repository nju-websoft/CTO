from trainer.dpo_score_trainer import dpo_score_train
from trainer.dpo_score_trainer_for_llama import dpo_score_train_llama

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--src_lang', type=str, default=None)
    parser.add_argument('--tgt_lang', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--preference_dataset_file', type=str, default=None)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--dpop_lambda', type=float, default=50)
    args = parser.parse_args()
    dpo_score_train_llama(args.model_path, args.src_lang, args.tgt_lang, args.output_dir, args.preference_dataset_file, args.lr)