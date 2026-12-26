import regex as re
def train_bpe(input_path:str,vocab_size:int,special_tokens:list):
    f=open(input_path,'r',encoding='utf-8')
    text=f.read()
    f.close()

    vocab={}
    for i in range(256):
        vocab[i]=bytes([i])
    curr_vocab_size=256

    for token in special_tokens:
        vocab[curr_vocab_size] = token.encode("utf-8")
        curr_vocab_size += 1
    
    merges=[]
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    if special_tokens:#needed some help in special token handling
        pattern = "|".join(re.escape(token) for token in
                        sorted(special_tokens, key=len, reverse=True))
        chunks = re.split(pattern, text)
    else:
        chunks = [text]

    pretoken_iter = (word for chunk in chunks
                    for word in re.finditer(PAT, chunk))
    dict={}
    for word in pretoken_iter:
        word_tuple=()
        for i in word.group().encode('utf-8'):
            word_tuple+=(bytes([i]),)

        if word_tuple not in dict:
            dict[word_tuple]=1
        elif word_tuple in dict:
            dict[word_tuple]+=1

    while curr_vocab_size<vocab_size:        
        merge_dict={}
        for word in dict:
            for i in range(len(word)-1):
                merge=(word[i],word[i+1])
                if merge not in merge_dict:
                    merge_dict[merge]=dict[word]
                elif merge in merge_dict:
                    merge_dict[merge]+=dict[word]

        max_freq=max(merge_dict.values())
        max_token=None
        for token,freq in merge_dict.items():
            if freq!=max_freq:
                continue

            if max_token is None:
                max_token=token
            elif max_token is not None:
                if token>max_token:
                    max_token=token

        merges.append(max_token)
        new_token=max_token[0]+max_token[1]
        vocab[curr_vocab_size]=new_token
        curr_vocab_size+=1


        for word in list(dict):
            i=0
            old_word=word
            word_change=False
            while i<len(word):
                if word[i:i+2]==max_token:
                    word=word[:i]+(new_token,)+word[i+2:]
                    word_change=True
                i+=1
            if word_change==True:
                dict[word]=dict.pop(old_word)

    return vocab,merges







        





            



        

    

    
    

            

