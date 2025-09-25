import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
# --- Класи середовища ---
CLASSES = ["clean_air", "polluted", "humid_hot", "smoky"]

# --- Генератор синтетичних даних ---
def generate_env_data(label, n=500):
    data = []
    for _ in range(n):
        if label == "clean_air":
            temp = np.random.normal(22, 1.0)   # °C
            hum  = np.random.normal(45, 5.0)   # %
            gas  = np.random.normal(100, 20)   # MQ-135 (умовні ppm)
        elif label == "polluted":
            temp = np.random.normal(25, 2.0)
            hum  = np.random.normal(50, 10.0)
            gas  = np.random.normal(400, 80)
        elif label == "humid_hot":
            temp = np.random.normal(30, 2.0)
            hum  = np.random.normal(80, 5.0)
            gas  = np.random.normal(200, 50)
        elif label == "smoky":
            temp = np.random.normal(24, 2.0)
            hum  = np.random.normal(55, 5.0)
            gas  = np.random.normal(800, 100)
        sample = [temp, hum, gas]
        data.append(sample)
    return np.array(data)

# --- Побудова датасету ---
X, y = [], []
for idx, cls in enumerate(CLASSES):
    d = generate_env_data(cls, n=500)
    X.append(d)
    y += [idx] * len(d)

X = np.vstack(X)
y = np.array(y)

print("Dataset:", X.shape, y.shape)

# --- Train/Val split зі стратифікацією ---
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Нормалізація ---
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# --- Модель ---
model = tf.keras.Sequential([
    layers.Input(shape=(X.shape[1],)),  # 3 features: temp, hum, gas
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(CLASSES), activation="softmax")
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# --- Навчання ---
history = model.fit(
    X_train, y_train,
    epochs=6,
    batch_size=32,
    validation_data=(X_val, y_val)
)

# --- Оцінка ---
y_pred = model.predict(X_val).argmax(axis=1)
print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=CLASSES))
print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# --- Збереження у TFLite ---
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
print("✅ Модель збережено")
model.save("env_model.h5")
joblib.dump(scaler, "scaler.pkl")
