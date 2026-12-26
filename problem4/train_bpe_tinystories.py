from train_bpe import train_bpe
input_path=""
vocab,merges=train_bpe(input_path,10000,"<|endoftext|>")
