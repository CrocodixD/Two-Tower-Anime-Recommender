import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from config import Config
from utils import seed_everything
from dataset import AnimeDataset
from model import TwoTowerModel
from loss import compute_loss, EarlyStopping

def train():
    seed_everything(Config.SEED)
    
    # 1. Load Data & Mappings
    print("--- Loading Data and Mappings ---")
    df_users = pd.read_csv(Config.USER_META_PATH)
    df_anime = pd.read_csv(Config.ANIME_META_PATH)
    
    with open(Config.GENRE_MAP_PATH, 'rb') as f:
        genre_map = pickle.load(f)
    with open(Config.CAT_MAP_PATH, 'rb') as f:
        cat_maps = pickle.load(f)
    # Studio map lấy từ utils vì thường được tạo động hoặc lưu riêng
    from utils import get_top_k_map
    studio_map = get_top_k_map(df_anime, 'studios', k=Config.TOP_K_STUDIOS)

    # 2. Datasets & Loaders
    data_params = {
        "user_meta_df": df_users,
        "anime_meta_df": df_anime,
        "genre_map": genre_map,
        "studio_map": studio_map,
        "cat_maps": cat_maps
    }

    train_ds = AnimeDataset(Config.TRAIN_PATH, phase='train', **data_params)
    val_ds = AnimeDataset(Config.VAL_PATH, phase='val', **data_params)

    train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    # 3. Model Initialization
    n_users = df_users['user_idx'].max() + 1
    n_animes = df_anime['anime_idx'].max() + 1
    n_genres = max(genre_map.values()) + 1
    n_studios = max(studio_map.values()) + 1
    cat_counts = [max(cat_maps[k].values()) + 1 for k in ['type', 'source', 'rating', 'status']]

    model = TwoTowerModel(Config, n_users, n_animes, n_genres, n_studios, cat_counts).to(Config.DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    early_stopping = EarlyStopping(patience=3, path=Config.MODEL_SAVE_PATH, verbose=True)

    # 4. Training Loop
    print(f"\n🚀 Start Training on {Config.DEVICE}")
    history = {'train': [], 'val': []}

    for epoch in range(Config.EPOCHS):
        # Training Phase
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}", leave=False)

        for batch in pbar:
            batch = {k: v.to(Config.DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()

            u_vec, a_vec = model(batch)
            loss = compute_loss(u_vec, a_vec, Config.DEVICE)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_train_loss = train_loss / len(train_loader)

        # Validation Phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(Config.DEVICE) for k, v in batch.items()}
                u_vec, a_vec = model(batch)
                val_loss += compute_loss(u_vec, a_vec, Config.DEVICE).item()

        avg_val_loss = val_loss / len(val_loader)
        
        history['train'].append(avg_train_loss)
        history['val'].append(avg_val_loss)
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("🛑 Early stopping triggered.")
            break

    # 5. Visualization
    _plot_history(history)
    print(f"✅ Training completed. Best model saved to {Config.MODEL_SAVE_PATH}")

def _plot_history(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history['train'], label='Train Loss')
    plt.plot(history['val'], label='Val Loss')
    plt.title('Model Loss Progress')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    train()