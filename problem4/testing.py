import regex as re
string='hello how are you?'
encoded=string.encode('utf-8')
print(list(encoded))

decoded=encoded.decode("utf-8")
print(decoded)
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
encoded=re.finditer(PAT,"hello world!")

for match in encoded:
    print(match.group())
    print(match.span())
    print(match.start())

print(bytes([66]))    

