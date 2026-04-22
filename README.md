# CNN+RNN Hybrid — Autonomous Robot Navigation
### Advanced Deep Learning for Robotics | AI & Robotics Student Project

---

## 🧠 Project Overview

This project implements a **CNN + LSTM hybrid deep learning model** for real-time autonomous robot navigation and obstacle detection. The model processes **sequences of camera frames**, combining spatial understanding (CNN) with temporal reasoning (RNN) to make safe navigation decisions.

---

## 🏗️ Architecture

```
[Frame Sequence: B × 10 × 3 × 64 × 64]
         │
         ▼
┌─────────────────────────────┐
│     CNN ENCODER             │   ← Processes each frame independently
│  Block 1: Conv 3→32         │
│  Block 2: Conv 32→64        │   Extracts:
│  Block 3: Conv 64→128       │   • Edges, textures
│  Block 4: Conv 128→256      │   • Object shapes
│  Projector: Linear → 256    │   • Semantic features
└──────────────┬──────────────┘
               │  (B, 10, 256) — feature sequence
               ▼
┌─────────────────────────────┐
│     LSTM (2 layers)         │   ← Understands MOTION over time
│     hidden_dim = 512        │
│     + Temporal Attention    │   Captures:
│     (soft weights per frame)│   • Object is approaching (not just present)
└──────────────┬──────────────┘   • Danger trajectory
               │  (B, 512) — context vector
               ▼
┌─────────────────────────────┐
│     NAVIGATION HEADS        │   ← Multi-task predictions
│  ① Obstacle Detection       │   → Binary [0/1]
│  ② Distance Estimation      │   → Regression [meters]
│  ③ Steering Command         │   → Regression [-45°, +45°]
│  ④ Speed Command            │   → Regression [0, 1]
│  ⑤ Danger Score             │   → Probability [0, 1]
└─────────────────────────────┘
```

**Total Parameters: ~5.2M**

---

## 📁 Project Structure

```
cnn_rnn_navigation/
├── model.py          ← Full PyTorch implementation
│   ├── CNNEncoder         (Spatial feature extractor)
│   ├── TemporalLSTM       (Temporal reasoning + attention)
│   ├── NavigationHead     (5 output heads)
│   ├── CNNRNNNavigator    (Full hybrid model)
│   ├── NavigationDataset  (Synthetic training data)
│   ├── NavigationLoss     (Multi-task loss function)
│   ├── train()            (Training loop)
│   └── NavigationInference (Real-time inference wrapper)
│
├── dashboard.html    ← Live visual dashboard (open in browser)
└── README.md         ← This file
```

---

## 🚀 Setup & Usage

### 1. Install Dependencies
```bash
pip install torch torchvision numpy matplotlib opencv-python
```

### 2. Train the Model
```bash
python model.py
```

This will:
- Build the CNN+RNN model
- Generate synthetic training data (obstacle approach sequences)
- Train for 15 epochs with cosine LR scheduling
- Plot training history → `training_history.png`
- Run a 30-step robot simulation
- Save model → `cnn_rnn_navigator.pth`

### 3. Open the Dashboard
Open `dashboard.html` in any browser. It simulates real-time inference with:
- Live camera feed with bounding boxes
- Temporal attention visualization
- Steering wheel and speed controls
- Robot path minimap
- Event log

---

## 🧩 Key Concepts Explained

### Why CNN + RNN?

| Component | Purpose | Analogy |
|-----------|---------|---------|
| **CNN** | "What does the robot see right now?" | Eyes |
| **LSTM** | "How is the scene changing over time?" | Short-term memory |
| **Attention** | "Which past frames matter most?" | Focus |
| **Nav Heads** | "What should the robot do?" | Decision-making |

### Temporal Attention
The LSTM learns to assign importance weights to each of the 10 input frames. When an obstacle is rapidly approaching, recent frames get high attention. In clear corridors, attention distributes evenly.

### Multi-task Loss
```
Total Loss = 2.0 × BCE(obstacle) 
           + 1.0 × MSE(distance) 
           + 1.5 × MSE(steering) 
           + 1.0 × MSE(speed) 
           + 2.0 × BCE(danger)
```
Obstacle detection and danger prediction are weighted higher because safety is the priority.

---

## 🔄 Navigation Logic

| Danger Score | Decision |
|---|---|
| > 0.8 | 🛑 Emergency Stop |
| 0.5 – 0.8 | ⚠️ Evade + Steer away |
| 0.2 – 0.5 | 🔄 Navigate + Adjust angle |
| < 0.2 | ✅ Full speed ahead |

---

## 🔧 Extending the Project

### Use Real Camera Data (ROS)
```python
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

bridge = CvBridge()
engine = NavigationInference(trained_model)

def image_callback(msg):
    frame = bridge.imgmsg_to_cv2(msg, "rgb8")
    frame = cv2.resize(frame, (64, 64)).astype(np.float32) / 255.0
    frame = frame.transpose(2, 0, 1)  # HWC → CHW
    prediction = engine.predict(frame)
    print(prediction)
```

### Scale to Larger Images
Change `img_size=64` to `img_size=224` and update the CNN projector layer. The `AdaptiveAvgPool2d` handles arbitrary input sizes.

### Add Depth Sensor Fusion
Concatenate depth map features with RGB features before the LSTM:
```python
# In CNNRNNNavigator.forward():
rgb_feats   = self.cnn_rgb(rgb_frames)
depth_feats = self.cnn_depth(depth_frames)
combined    = torch.cat([rgb_feats, depth_feats], dim=-1)
```

---

## 📊 Expected Results

After 15 epochs on synthetic data:
- **Train Loss**: ~0.30–0.45
- **Val Loss**: ~0.35–0.55
- **Obstacle Detection Accuracy**: ~85–92%
- **Steering MAE**: ~5–8 degrees

---

## 🏆 Learning Outcomes

1. **CNN for spatial feature extraction** from image sequences
2. **LSTM for temporal dynamics** — understanding motion not just position
3. **Multi-task learning** — one model, multiple outputs
4. **Attention mechanisms** — interpretability in time series
5. **End-to-end training** for robotics navigation
