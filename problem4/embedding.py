import torch.nn
import torch.nn.modules

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings=num_embeddings
        self.embedding_dim=embedding_dim
        self.device=device
        self.dtype=dtype
        embeddingtemp=torch.empty(num_embeddings,embedding_dim,device=device,dtype=dtype)
        self.embedding=torch.nn.init.trunc_normal_(embeddingtemp,mean=0,std=1,a=-3,b=3)
        self.embedding=torch.nn.Parameter(self.embedding,requires_grad=True)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[token_ids]