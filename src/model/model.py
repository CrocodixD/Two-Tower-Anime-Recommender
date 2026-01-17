import torch
import torch.nn as nn
import torch.nn.functional as F

class TwoTowerModel(nn.Module):
    def __init__(self, config, n_users, n_animes, n_genres, n_studios, cat_counts):
        super().__init__()
        
        # User Tower
        self.u_emb = nn.Embedding(n_users, config.EMBEDDING_DIM)
        self.g_emb = nn.Embedding(4, config.SMALL_EMB_DIM) # Gender: 0, 1, 2, 3
        
        u_inp_dim = config.EMBEDDING_DIM + config.SMALL_EMB_DIM + 6
        self.u_mlp = self._build_mlp(u_inp_dim, config)
        
        # Anime Tower
        self.a_emb = nn.Embedding(n_animes, config.EMBEDDING_DIM)
        self.gn_emb = nn.Embedding(n_genres, config.SMALL_EMB_DIM, padding_idx=0)
        self.st_emb = nn.Embedding(n_studios, config.SMALL_EMB_DIM, padding_idx=0)
        self.c_embs = nn.ModuleList([
            nn.Embedding(count, config.SMALL_EMB_DIM) for count in cat_counts
        ])
        
        # Dim: Anime ID + Genre + Studio + 4 Categories + 4 Numerical Features
        a_inp_dim = config.EMBEDDING_DIM + (6 * config.SMALL_EMB_DIM) + 4 
        self.a_mlp = self._build_mlp(a_inp_dim, config)

    def _build_mlp(self, in_dim, config):
        layers = []
        curr = in_dim
        for h in config.HIDDEN_DIMS:
            layers.extend([
                nn.Linear(curr, h),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT)
            ])
            curr = h
        
        # Output layer (Projection head)
        layers.append(nn.Linear(curr, config.EMBEDDING_DIM))
        return nn.Sequential(*layers)

    def forward(self, batch):
        # Process User Tower
        u_cat = torch.cat([
            self.u_emb(batch['user_idx']), 
            self.g_emb(batch['gender_idx']), 
            batch['user_num_feats']
        ], dim=1)
        u_vec = self.u_mlp(u_cat)
        
        # Process Anime Tower
        gn = self.gn_emb(batch['genre_ids']).mean(dim=1)
        st = self.st_emb(batch['studio_ids']).mean(dim=1)
        cats = [emb(batch['cat_idxs'][:, i]) for i, emb in enumerate(self.c_embs)]
        
        a_cat = torch.cat([
            self.a_emb(batch['anime_idx']), 
            gn, 
            st
        ] + cats + [batch['anime_num_feats']], dim=1)
        a_vec = self.a_mlp(a_cat)
        
        # Normalize vectors for Cosine Similarity
        return F.normalize(u_vec, p=2, dim=1), F.normalize(a_vec, p=2, dim=1)