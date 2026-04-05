import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Load extracted features
X = np.load("X_features_video.npy")
y = np.load("y_labels_video.npy")


print("Features shape:", X.shape)
print("Labels shape:", y.shape)

NUM_CLASSES = 5
TIMESTEPS = X.shape[1]
FEATURE_DIM = X.shape[2]

# One-hot encode labels
y = to_categorical(y, NUM_CLASSES)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# LSTM Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(TIMESTEPS, FEATURE_DIM)),
    tf.keras.layers.LSTM(128),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])


model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=4
)

# Save model
model.save("cnn_lstm_soccer_model.h5")

# Final evaluation
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc*100:.2f}%")

