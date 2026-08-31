# Learning Rate Scheduler Subsystem (`llm/scheduler`)

The **Learning Rate Scheduler Subsystem** orchestrates learning rate progression during pre-training and fine-tuning, supporting the modern **Warmup-Stable-Decay (WSD)** schedule alongside classical **Cosine**, **Linear Warmup**, **Constant**, and **Polynomial** schedules.

---

## 1. Supported Scheduler Strategies

### A. Warmup-Stable-Decay (`WSDScheduler` / DeepSeek & MiniCPM Schedule)
WSD divides training into three distinct regimes:

```text
  Learning Rate
      ▲
Max LR│      ┌─────────────────────────┐ (Stable Phase)
      │     /                           \
      │    /                             \
      │   / (Warmup)                      \ (1-Cosine Decay)
Min LR│──/                                 └─────────────── (Floor)
      └────────────────────────────────────────────────────────► Global Step
        0   T_warmup               T_decay_start     T_total
```

1. **Linear Warmup Phase ($t \le T_{\text{warmup}}$)**:
   $$\text{lr}(t) = \text{min\_lr} + (\text{max\_lr} - \text{min\_lr}) \cdot \frac{t}{T_{\text{warmup}}}$$
2. **Stable / Constant Phase ($T_{\text{warmup}} < t \le T_{\text{decay\_start}}$)**:
   $$\text{lr}(t) = \text{max\_lr}$$
3. **Decay Phase ($T_{\text{decay\_start}} < t \le T_{\text{total}}$)**:
   $$\text{decay\_ratio} = \frac{t - T_{\text{decay\_start}}}{T_{\text{total}} - T_{\text{decay\_start}}}$$
   $$\text{lr}(t) = \text{min\_lr} + (\text{max\_lr} - \text{min\_lr}) \cdot 0.5 \left( 1.0 + \cos(\pi \cdot \text{decay\_ratio}) \right)$$
4. **Floor Phase ($t > T_{\text{total}}$)**:
   $$\text{lr}(t) = \text{min\_lr}$$

* **Why WSD is Superior**: In standard cosine decay, the total step count $T_{\text{total}}$ must be fixed in advance. With WSD, checkpoints saved during the *Stable Phase* can be branched and decayed at any arbitrary compute budget or continued indefinitely.

### B. Warmup-Cosine (`WarmupCosineScheduler`)
Standard GPT-2 / Llama 2 schedule decaying continuously after the warmup period.

---

## 2. Usage via `SchedulerFactory`

```python
import torch
from llm.scheduler import SchedulerFactory

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# Instantiate WSD Scheduler
scheduler = SchedulerFactory.create(
    optimizer=optimizer,
    strategy="wsd",
    max_learning_rate=3e-4,
    min_learning_rate=3e-5,
    warmup_steps=2000,
    total_training_steps=100000,
    decay_ratio=0.15,  # 15% decay phase at the end
)

# Step inside training loop
for step in range(1, 100001):
    # ... forward, backward, optimizer.step() ...
    scheduler.step()
```
