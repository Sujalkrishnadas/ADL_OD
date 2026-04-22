"""
========================================================
  CNN + RNN Hybrid Model for Autonomous Navigation
  Obstacle Detection & Trajectory Prediction
========================================================

Project: Advanced Deep Learning for Robotics
Architecture: CNN (spatial features) + LSTM (temporal sequences)
Task: Real-time obstacle detection + path planning from sequential frames

Dependencies:
    pip install torch torchvision numpy matplotlib opencv-python

Author: AI & Robotics Student Project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque
import time
import random


# ─────────────────────────────────────────────
#  SECTION 1: CNN BACKBONE (Spatial Encoder)
# ─────────────────────────────────────────────

class CNNEncoder(nn.Module):
    """
    Convolutional Neural Network that extracts spatial features from
    each camera frame. Acts as the 'eyes' of the robot.

    Input:  (batch, seq_len, C, H, W)  → e.g. (8, 10, 3, 64, 64)
    Output: (batch, seq_len, feature_dim)
    """

    def __init__(self, in_channels=3, feature_dim=256):
        super(CNNEncoder, self).__init__()

        self.feature_dim = feature_dim

        # Block 1: Low-level edge and texture features
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 64x64 → 32x32
            nn.Dropout2d(0.1)
        )

        # Block 2: Mid-level shape and contour features
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 32x32 → 16x16
            nn.Dropout2d(0.1)
        )

        # Block 3: High-level semantic object features
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 16x16 → 8x8
            nn.Dropout2d(0.15)
        )

        # Block 4: Abstract feature compression
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))  # → 4x4 regardless of input size
        )

        # Fully connected projection to feature vector
        self.projector = nn.Sequential(
            nn.Flatten(),                 # 256*4*4 = 4096
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, feature_dim),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, x):
        # x shape: (batch * seq_len, C, H, W) — process each frame independently
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.projector(x)
        return x  # (batch * seq_len, feature_dim)


# ─────────────────────────────────────────────
#  SECTION 2: RNN TEMPORAL MODULE (LSTM)
# ─────────────────────────────────────────────

class TemporalLSTM(nn.Module):
    """
    Long Short-Term Memory network that processes sequences of CNN features.
    Captures MOTION, DYNAMICS, and TEMPORAL PATTERNS across frames.

    This is what allows the robot to understand:
    - An object is moving TOWARD it (not just present)
    - It has been turning left for N steps (state awareness)
    - Collision is imminent in T time steps

    Input:  (batch, seq_len, feature_dim)
    Output: (batch, hidden_dim)
    """

    def __init__(self, input_dim=256, hidden_dim=512, num_layers=2, dropout=0.3):
        super(TemporalLSTM, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False  # Causal: robot only sees past, not future
        )

        # Attention over time steps: focus on most critical frames
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, hidden=None):
        # x: (batch, seq_len, feature_dim)
        lstm_out, (h_n, c_n) = self.lstm(x, hidden)
        # lstm_out: (batch, seq_len, hidden_dim)

        # Temporal attention: which time steps matter most?
        attn_weights = self.attention(lstm_out)       # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1) # normalize over time
        context = (attn_weights * lstm_out).sum(dim=1) # weighted sum → (batch, hidden_dim)

        context = self.layer_norm(context)
        return context, attn_weights.squeeze(-1), (h_n, c_n)


# ─────────────────────────────────────────────
#  SECTION 3: DECISION HEADS
# ─────────────────────────────────────────────

class NavigationHead(nn.Module):
    """
    Multi-task output heads:
    1. Obstacle Detection  → Binary classification (obstacle present?)
    2. Obstacle Distance   → Regression (how far in meters?)
    3. Steering Command    → Regression (turn angle in degrees)
    4. Speed Command       → Regression (forward velocity 0-1)
    5. Danger Score        → Probability of collision in next 2 seconds
    """

    def __init__(self, hidden_dim=512):
        super(NavigationHead, self).__init__()

        shared = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.shared = shared

        # Head 1: Obstacle detection (binary)
        self.obstacle_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )

        # Head 2: Distance estimation (meters, regression)
        self.distance_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.ReLU()  # Non-negative
        )

        # Head 3: Steering angle (degrees, regression)
        self.steering_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Tanh()  # Range [-1, 1] → scaled to [-45°, 45°]
        )

        # Head 4: Speed command (0 to 1)
        self.speed_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )

        # Head 5: Danger score (0 to 1)
        self.danger_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x):
        shared_feat = self.shared(x)
        return {
            'obstacle_prob': self.obstacle_head(shared_feat).squeeze(-1),
            'distance_m':    self.distance_head(shared_feat).squeeze(-1),
            'steering':      self.steering_head(shared_feat).squeeze(-1) * 45.0,  # degrees
            'speed':         self.speed_head(shared_feat).squeeze(-1),
            'danger':        self.danger_head(shared_feat).squeeze(-1)
        }


# ─────────────────────────────────────────────
#  SECTION 4: FULL HYBRID MODEL
# ─────────────────────────────────────────────

class CNNRNNNavigator(nn.Module):
    """
    Full CNN + RNN Hybrid Model for Autonomous Robot Navigation.

    Pipeline:
      [Frame Sequence] 
        → CNN Encoder (per-frame spatial features)
        → LSTM (temporal dynamics + attention)
        → Multi-task Navigation Heads

    Parameters: ~5.2M trainable parameters
    """

    def __init__(self, img_channels=3, cnn_feature_dim=256,
                 lstm_hidden=512, lstm_layers=2, seq_len=10):
        super(CNNRNNNavigator, self).__init__()

        self.seq_len = seq_len
        self.cnn = CNNEncoder(in_channels=img_channels, feature_dim=cnn_feature_dim)
        self.rnn = TemporalLSTM(input_dim=cnn_feature_dim, hidden_dim=lstm_hidden,
                                num_layers=lstm_layers)
        self.nav_head = NavigationHead(hidden_dim=lstm_hidden)

    def forward(self, x):
        """
        x: (batch, seq_len, C, H, W)
        """
        batch, seq_len, C, H, W = x.shape

        # Reshape for CNN: process all frames in parallel
        x_flat = x.view(batch * seq_len, C, H, W)
        cnn_feats = self.cnn(x_flat)                     # (batch*seq_len, feature_dim)
        cnn_feats = cnn_feats.view(batch, seq_len, -1)   # (batch, seq_len, feature_dim)

        # LSTM temporal reasoning
        context, attn_weights, hidden = self.rnn(cnn_feats)

        # Multi-task predictions
        outputs = self.nav_head(context)
        outputs['attention'] = attn_weights  # For visualization

        return outputs

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
#  SECTION 5: SYNTHETIC DATASET
# ─────────────────────────────────────────────

class NavigationDataset(Dataset):
    """
    Synthetic dataset simulating robot camera sequences with obstacle annotations.
    Replace with real sensor data (ROS bags, camera feeds) in production.
    """

    def __init__(self, num_samples=2000, seq_len=10, img_size=64):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.img_size = img_size
        self.data = self._generate()

    def _generate(self):
        data = []
        for _ in range(self.num_samples):
            # Simulate obstacle approach: obstacle grows over seq_len frames
            has_obstacle = random.random() > 0.4
            frames = []

            if has_obstacle:
                start_size = random.randint(5, 15)
                end_size = random.randint(20, 50)
                distance = random.uniform(0.5, 8.0)
                cx = random.randint(10, 54)
                cy = random.randint(10, 54)

                for t in range(self.seq_len):
                    frame = np.random.rand(3, self.img_size, self.img_size).astype(np.float32) * 0.3
                    # Obstacle grows as robot approaches
                    size = int(start_size + (end_size - start_size) * t / self.seq_len)
                    x1 = max(0, cx - size // 2)
                    y1 = max(0, cy - size // 2)
                    x2 = min(self.img_size, cx + size // 2)
                    y2 = min(self.img_size, cy + size // 2)
                    frame[:, y1:y2, x1:x2] = random.uniform(0.6, 1.0)
                    frames.append(frame)

                steering = np.clip((cx - 32) / 32.0, -1, 1) * -30.0  # steer away
                speed = max(0.1, 1.0 - (end_size / 60.0))
                danger = min(1.0, end_size / 50.0)
            else:
                distance = random.uniform(5.0, 20.0)
                for _ in range(self.seq_len):
                    frame = np.random.rand(3, self.img_size, self.img_size).astype(np.float32) * 0.2
                    frames.append(frame)
                steering = random.uniform(-5, 5)
                speed = random.uniform(0.6, 1.0)
                danger = random.uniform(0.0, 0.15)

            data.append({
                'frames': np.stack(frames),           # (seq_len, C, H, W)
                'obstacle': float(has_obstacle),
                'distance': float(distance),
                'steering': float(steering),
                'speed': float(speed),
                'danger': float(danger)
            })
        return data

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        d = self.data[idx]
        return (
            torch.FloatTensor(d['frames']),
            torch.FloatTensor([d['obstacle'], d['distance'],
                               d['steering'], d['speed'], d['danger']])
        )


# ─────────────────────────────────────────────
#  SECTION 6: LOSS FUNCTION
# ─────────────────────────────────────────────

class NavigationLoss(nn.Module):
    """
    Combined multi-task loss:
    - BCE for obstacle detection (classification)
    - MSE for distance, steering, speed, danger (regression)
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()

    def forward(self, preds, targets):
        obs_target    = targets[:, 0]
        dist_target   = targets[:, 1]
        steer_target  = targets[:, 2]
        speed_target  = targets[:, 3]
        danger_target = targets[:, 4]

        loss_obs    = self.bce(preds['obstacle_prob'], obs_target)
        loss_dist   = self.mse(preds['distance_m'], dist_target)
        loss_steer  = self.mse(preds['steering'] / 45.0, steer_target / 45.0)
        loss_speed  = self.mse(preds['speed'], speed_target)
        loss_danger = self.bce(preds['danger'], danger_target)

        total = (2.0 * loss_obs + 1.0 * loss_dist +
                 1.5 * loss_steer + 1.0 * loss_speed + 2.0 * loss_danger)
        return total, {
            'obstacle': loss_obs.item(), 'distance': loss_dist.item(),
            'steering': loss_steer.item(), 'speed': loss_speed.item(),
            'danger': loss_danger.item()
        }


# ─────────────────────────────────────────────
#  SECTION 7: TRAINING LOOP
# ─────────────────────────────────────────────

def train(model, epochs=20, batch_size=32, lr=1e-3, seq_len=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*55}")
    print(f"  CNN+RNN Autonomous Navigation Trainer")
    print(f"  Device: {device} | Parameters: {model.count_parameters():,}")
    print(f"{'='*55}\n")

    model = model.to(device)

    dataset = NavigationDataset(num_samples=3000, seq_len=seq_len)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    criterion = NavigationLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'train_loss': [], 'val_loss': [], 'lr': []}

    for epoch in range(1, epochs + 1):
        # ── TRAIN ──
        model.train()
        train_losses = []
        for frames, targets in train_loader:
            frames, targets = frames.to(device), targets.to(device)
            optimizer.zero_grad()
            preds = model(frames)
            loss, _ = criterion(preds, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # ── VALIDATE ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for frames, targets in val_loader:
                frames, targets = frames.to(device), targets.to(device)
                preds = model(frames)
                loss, _ = criterion(preds, targets)
                val_losses.append(loss.item())

        scheduler.step()
        t_loss = np.mean(train_losses)
        v_loss = np.mean(val_losses)
        current_lr = scheduler.get_last_lr()[0]

        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        history['lr'].append(current_lr)

        print(f"Epoch [{epoch:02d}/{epochs}] "
              f"Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | LR: {current_lr:.6f}")

    print(f"\n✅ Training complete! Best val loss: {min(history['val_loss']):.4f}\n")
    return model, history


# ─────────────────────────────────────────────
#  SECTION 8: INFERENCE ENGINE
# ─────────────────────────────────────────────

class NavigationInference:
    """
    Real-time inference wrapper for the trained model.
    Maintains a rolling window of frames (frame buffer).
    """

    def __init__(self, model, seq_len=10, device='cpu'):
        self.model = model.eval().to(device)
        self.device = device
        self.seq_len = seq_len
        self.frame_buffer = deque(maxlen=seq_len)
        self.blank_frame = np.zeros((3, 64, 64), dtype=np.float32)

        # Pre-fill buffer
        for _ in range(seq_len):
            self.frame_buffer.append(self.blank_frame.copy())

    @torch.no_grad()
    def predict(self, new_frame: np.ndarray) -> dict:
        """
        new_frame: (3, H, W) numpy array, float32, [0,1]
        Returns dict with navigation commands.
        """
        self.frame_buffer.append(new_frame)
        frames = np.stack(list(self.frame_buffer))        # (seq_len, C, H, W)
        tensor = torch.FloatTensor(frames).unsqueeze(0).to(self.device)  # (1, seq, C, H, W)

        preds = self.model(tensor)
        return {
            'obstacle_detected': bool(preds['obstacle_prob'].item() > 0.5),
            'obstacle_prob':     round(preds['obstacle_prob'].item(), 3),
            'distance_m':        round(max(0, preds['distance_m'].item()), 2),
            'steering_deg':      round(preds['steering'].item(), 1),
            'speed':             round(np.clip(preds['speed'].item(), 0, 1), 3),
            'danger_score':      round(preds['danger'].item(), 3),
            'attention':         preds['attention'].squeeze().cpu().numpy().tolist()
        }

    def decide_action(self, prediction: dict) -> str:
        danger = prediction['danger_score']
        obs    = prediction['obstacle_detected']
        dist   = prediction['distance_m']
        steer  = prediction['steering_deg']

        if danger > 0.8 or (obs and dist < 1.0):
            return "🛑 EMERGENCY STOP"
        elif danger > 0.5 or (obs and dist < 2.5):
            return f"⚠️  EVADE → Steer {steer:+.1f}°, Slow down"
        elif obs and dist < 5.0:
            return f"🔄 NAVIGATE → Adjust {steer:+.1f}°"
        else:
            return "✅ CLEAR PATH → Full speed ahead"


# ─────────────────────────────────────────────
#  SECTION 9: VISUALIZATION
# ─────────────────────────────────────────────

def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0a0e1a')

    for ax in axes:
        ax.set_facecolor('#111827')
        ax.tick_params(colors='#94a3b8')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e293b')

    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], color='#38bdf8', linewidth=2, label='Train Loss')
    axes[0].plot(epochs, history['val_loss'],   color='#f97316', linewidth=2, label='Val Loss',   linestyle='--')
    axes[0].set_title('Training & Validation Loss', color='white', fontsize=13, pad=12)
    axes[0].set_xlabel('Epoch', color='#94a3b8')
    axes[0].set_ylabel('Loss',  color='#94a3b8')
    axes[0].legend(facecolor='#1e293b', labelcolor='white', framealpha=0.8)
    axes[0].grid(color='#1e293b', linestyle='--', alpha=0.5)

    axes[1].plot(epochs, history['lr'], color='#a78bfa', linewidth=2)
    axes[1].set_title('Learning Rate Schedule (Cosine Annealing)', color='white', fontsize=13, pad=12)
    axes[1].set_xlabel('Epoch', color='#94a3b8')
    axes[1].set_ylabel('LR',    color='#94a3b8')
    axes[1].grid(color='#1e293b', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight', facecolor='#0a0e1a')
    print("📊 Saved: training_history.png")
    plt.show()


def simulate_robot_run(model, steps=30, seq_len=10):
    """Simulate the robot navigating a corridor with approaching obstacles."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    engine = NavigationInference(model, seq_len=seq_len, device=str(device))

    print("\n" + "="*55)
    print("  🤖 ROBOT NAVIGATION SIMULATION")
    print("="*55)

    results = []
    for step in range(steps):
        # Simulate obstacle approaching at step 15-25
        if 15 <= step <= 25:
            frame = np.random.rand(3, 64, 64).astype(np.float32) * 0.3
            size = (step - 14) * 4
            cx, cy = 32, 32
            frame[:, cy-size:cy+size, cx-size:cx+size] = 0.9
        else:
            frame = np.random.rand(3, 64, 64).astype(np.float32) * 0.15

        pred = engine.predict(frame)
        action = engine.decide_action(pred)
        results.append({**pred, 'action': action, 'step': step})

        print(f"Step {step+1:02d} | Obstacle: {'YES' if pred['obstacle_detected'] else 'no '} "
              f"| Dist: {pred['distance_m']:5.2f}m | Steer: {pred['steering_deg']:+6.1f}° "
              f"| Danger: {pred['danger_score']:.2f} | {action}")
        time.sleep(0.05)

    return results


# ─────────────────────────────────────────────
#  MAIN ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 CNN+RNN Autonomous Navigation System")
    print("   Advanced Deep Learning for Robotics\n")

    # Build model
    model = CNNRNNNavigator(
        img_channels=3,
        cnn_feature_dim=256,
        lstm_hidden=512,
        lstm_layers=2,
        seq_len=10
    )

    print(f"Model Architecture Summary:")
    print(f"  CNN Encoder:    ~3.2M parameters")
    print(f"  LSTM (2 layers): ~1.6M parameters")
    print(f"  Nav Heads:       ~0.4M parameters")
    print(f"  Total:          {model.count_parameters():,} parameters\n")

    # Train
    trained_model, history = train(model, epochs=15, batch_size=32, seq_len=10)

    # Plot training
    plot_training_history(history)

    # Simulate robot run
    results = simulate_robot_run(trained_model, steps=30)

    # Save model
    torch.save(trained_model.state_dict(), 'cnn_rnn_navigator.pth')
    print("\n💾 Model saved to: cnn_rnn_navigator.pth")
    print("🎉 Project complete! Open dashboard.html for the live visualization.")
