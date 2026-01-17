import torch
import torch.nn as nn

def compute_loss(u_vec, a_vec, device, temperature=0.1):
    """
    Tính Contrastive Loss (In-batch Softmax).
    Mục tiêu: Đưa cặp (user, anime) tương tác gần nhau hơn và đẩy các cặp khác xa ra.
    """
    # Tính ma trận Cosine Similarity giữa các cặp trong Batch
    scores = torch.matmul(u_vec, a_vec.t())
    
    # Scale bằng Temperature để làm sắc nét phân phối xác suất
    scores = scores / temperature
    
    # Ground truth: Đường chéo chính là các cặp tích cực (Positive pairs)
    targets = torch.arange(scores.size(0)).to(device)
    
    return nn.CrossEntropyLoss()(scores, targets)

class EarlyStopping:
    """
    Hỗ trợ dừng sớm việc huấn luyện nếu Validation Loss không cải thiện.
    """
    def __init__(self, patience=3, delta=0, path='checkpoint.pth', verbose=False):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss improved ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...")
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss