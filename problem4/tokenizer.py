import pickle
import regex as re
class Tokenizer:
    def __init__(self,vocab, merges, special_tokens=None):
        self.vocab=vocab
        self.merges=merges
        self.special_tokens=special_tokens or []
        self.special_pattern="|".join(re.escape(token) for token in sorted(self.special_tokens,key=len,reverse=True))

        vocab_size=len(vocab)
        self.lookup={}
        for i in self.vocab:
            self.lookup[self.vocab[i]]=i
             
        if special_tokens is not None:
            for token in special_tokens:
                token=token.encode('utf-8')
                if token not in self.lookup:
                    self.vocab[vocab_size]=token
                    self.lookup[token]=vocab_size
                    vocab_size+=1
                    


        
             
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath,'rb') as f:
            vocab=pickle.load(f)

        with open(merges_filepath,'rb') as m:
            merges=pickle.load(m) 

        return Tokenizer(vocab,merges,special_tokens)    


    def encode_normal(self, text: str) -> list[int]:
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        pretoken_iter=re.finditer(PAT,text)

        text_list=[]
        for word in pretoken_iter:
                        word_tuple=()
                        for i in word.group().encode('utf-8'):
                            word_tuple+=(bytes([i]),)
                
                        text_list.append(word_tuple)

        for merge in self.merges:
            j=0
            for word in text_list:
                i=0
                
                word_change=False
                while i<len(word):
                    if word[i:i+2]==merge:
                        word=word[:i]+(merge[0]+merge[1],)+word[i+2:]
                        word_change=True
                    i+=1
                if word_change==True:
                    text_list[j]=word
                                         
                j+=1                               

        encoded=[]
        for word in text_list:
             for w in word:
                  encoded.append(self.lookup[w])                    

        return encoded


    def encode(self,text:str)->list[int]:
        if not self.special_tokens:
            return self.encode_normal(text)

        chunks=re.split(f"({self.special_pattern})",text)
        encoded=[]

        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self.special_tokens:
                encoded.append(self.lookup[chunk.encode('utf-8')])
            else:
                encoded.extend(self.encode_normal(chunk))

        return encoded

    def decode(self, ids: list[int]) -> str:
         decoded=b''
         for i in range(len(ids)):
            if i==0:
                 decoded=self.vocab[ids[i]]
            else:
                 decoded=decoded+self.vocab[ids[i]]

         return decoded.decode("utf-8",errors="replace")

    def encode_iterable(self, iterable):
         
         for i in iterable:
              yield from self.encode(i)       
                 
                            
                
             