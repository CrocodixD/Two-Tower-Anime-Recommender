import pandas as pd
import pickle
import os
from config import Config
from utils import get_top_k_map, get_categorical_maps
from dataset import AnimeDataset

def run_preprocessing():
    # 1. Load Metadata
    print("--- Loading Metadata ---")
    df_users = pd.read_csv(Config.USER_META_PATH)
    df_anime = pd.read_csv(Config.ANIME_META_PATH)

    # 2. Xử lý Mappings
    print("--- Generating/Loading Maps ---")

    # 2.1. Genre Map
    if os.path.exists(Config.GENRE_MAP_PATH):
        print(f"Loading genre_map from {Config.GENRE_MAP_PATH}")
        with open(Config.GENRE_MAP_PATH, 'rb') as f:
            genre_map = pickle.load(f)
    else:
        print("Creating new genre_map...")
        all_genres = set()
        for x in df_anime['genres'].fillna('').astype(str):
            if x:
                all_genres.update([g.strip() for g in x.split(',') if g.strip()])
        
        genre_map = {val: i + 1 for i, val in enumerate(sorted(all_genres))}
        with open(Config.GENRE_MAP_PATH, 'wb') as f:
            pickle.dump(genre_map, f)
        print(f"Saved genre_map: {len(genre_map)} genres")

    # 2.2. Studio Map (Top K)
    studio_map = get_top_k_map(df_anime, 'studios', k=Config.TOP_K_STUDIOS)

    # 2.3. Categorical Maps (Type, Source, Rating, Status)
    cat_cols = ['type', 'source', 'rating', 'status']
    cat_maps = get_categorical_maps(df_anime, cat_cols)
    
    with open(Config.CAT_MAP_PATH, 'wb') as f:
        pickle.dump(cat_maps, f)
    print(f"Saved categorical maps to {Config.CAT_MAP_PATH}")

    # 3. Khởi tạo Datasets (Kiểm tra logic)
    print("\n--- Initializing Datasets ---")
    
    data_params = {
        "user_meta_df": df_users,
        "anime_meta_df": df_anime,
        "genre_map": genre_map,
        "studio_map": studio_map,
        "cat_maps": cat_maps
    }

    train_dataset = AnimeDataset(interaction_path=Config.TRAIN_PATH, phase='train', **data_params)
    val_dataset = AnimeDataset(interaction_path=Config.VAL_PATH, phase='val', **data_params)
    test_dataset = AnimeDataset(interaction_path=Config.TEST_PATH, phase='test', **data_params)

    # 4. Kiểm tra mẫu dữ liệu đầu ra
    print("\n--- Testing Sample ---")
    sample = train_dataset[0]
    print(f"Keys: {list(sample.keys())}")
    print(f"User Index: {sample['user_idx'].item()}")
    print(f"Label: {sample['label'].item()}")
    print("✅ Preprocessing and Map generation completed.")

if __name__ == "__main__":
    run_preprocessing()