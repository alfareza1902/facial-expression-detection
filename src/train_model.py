import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def build_model():
    model = Sequential([
        Conv2D(64, (3,3), activation='relu', input_shape=(48,48,1)),
        MaxPooling2D(2,2),

        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Conv2D(256, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(7, activation='softmax')  # 7 ekspresi dasar FER2013
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    train_dir = './data/fer2013/train'
    val_dir = './data/fer2013/val'

    datagen = ImageDataGenerator(rescale=1/255)

    train_gen = datagen.flow_from_directory(
        train_dir,
        target_size=(48,48),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical'
    )

    val_gen = datagen.flow_from_directory(
        val_dir,
        target_size=(48,48),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical'
    )

    model = build_model()
    model.summary()

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=40
    )

    os.makedirs('./models', exist_ok=True)
    model.save('./models/expression_model.h5')
    print("Model saved to models/expression_model.h5 ✔️")

if __name__ == "__main__":
    main()
