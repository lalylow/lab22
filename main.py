import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier

# ===== Шаг 1. Один нейрон =====
x = np.array([3.0, 2.0])
w = np.array([0.5, -1.0])
b = 0.25
z = x @ w + b
print('z:', z, 'ReLU:', max(0, z))

# ===== Шаг 2. Обучение веса =====
x = np.array([1., 2., 3., 4.])
y = 2*x
weight = 0.0
lr = 0.05
history = []
for epoch in range(30):
    pred = weight*x
    error = pred-y
    loss = np.mean(error**2)
    history.append(loss)
    grad = 2*np.mean(error*x)
    weight -= lr*grad
print('Bec:', round(weight, 4))
print('Loss:', history[0], '->', history[-1])
plt.plot(history, marker='.')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.tight_layout()
plt.savefig('loss.png', dpi=140)
plt.close()

# ===== Шаг 3. XOR =====
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,0])
net = MLPClassifier(hidden_layer_sizes=(8,), activation='tanh',
        solver='lbfgs', max_iter=1000, random_state=42)
net.fit(X, y)
print('XOR:', net.predict(X))
print('Слои весов:', [a.shape for a in net.coefs_])

# ===== Задание 1. Измените активацию =====
print('\n--- Задание 1: b=1.0 ---')
b1 = 1.0
z1 = x[:2] @ w + b1 if False else None  # не используем, см. ниже
z_new = np.array([3.0, 2.0]) @ w + b1
print('z:', z_new, 'ReLU:', max(0, z_new))

# ===== Задание 2. Скорость обучения =====
print('\n--- Задание 2: lr ---')
for lr_val in (0.01, 0.05, 0.15):
    weight = 0.0
    hist = []
    for epoch in range(30):
        pred = weight*x
        error = pred-y
        loss = np.mean(error**2)
        hist.append(loss)
        grad = 2*np.mean(error*x)
        weight -= lr_val*grad
    print(f'lr={lr_val}: first={hist[0]:.3f} last={hist[-1]:.3f}')
    plt.plot(hist, marker='.')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.title(f'lr={lr_val}')
    plt.tight_layout()
    plt.savefig(f'loss_lr_{lr_val}.png', dpi=140)
    plt.close()

# ===== Задание 3. Архитектура =====
print('\n--- Задание 3: архитектура ---')
for hidden in [(2,), (8,)]:
    n = MLPClassifier(hidden_layer_sizes=hidden, activation='tanh',
            solver='lbfgs', max_iter=1000, random_state=42)
    n.fit(X, y)
    print(f'hidden={hidden}: pred={n.predict(X)} shapes={[a.shape for a in n.coefs_]}')

n_alpha = MLPClassifier(hidden_layer_sizes=(8,), activation='tanh',
        solver='lbfgs', max_iter=1000, random_state=42, alpha=0.1)
n_alpha.fit(X, y)
print(f'alpha=0.1: pred={n_alpha.predict(X)}')

# ===== Мини-челлендж =====
print('\n--- Мини-челлендж ---')
# пример: сеть может ошибиться на новом входе? проверим вероятности
print('probabilities:', net.predict_proba(X))