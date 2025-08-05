# src/train_model.py (FINAL WORKING VERSION)
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.model_selection import KFold
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os
import logging
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
import glob

# Setup logging
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "train_model_enhanced.log")

logging.basicConfig(
    filename=log_file,
    filemode='a',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# ====================== DATA LOADING ======================
def load_latest_dataset():
    """Load the most recent processed data"""
    latest_file = max(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "landmarks", "landmarks_*.npz")), 
                    key=os.path.getctime)
    data = np.load(latest_file)
    
    logging.info(f"Loaded dataset: {latest_file}")
    logging.info(f"Total sequences: {len(data['X'])}")
    logging.info(f"Classes available: {list(data['classes'])}")
    logging.info(f"Class distribution: {dict(zip(data['classes'], np.bincount(data['y'])))}")
    
    print(f"\n🔍 Loaded {len(data['X'])} sequences from {latest_file}")
    print(f"📊 Classes: {list(data['classes'])}")
    print(f"📦 Data shape: {data['X'].shape}")
    print(f"🔢 Class counts: {', '.join([f'{cls}={sum(data['y']==i)}' for i, cls in enumerate(data['classes'])])}")
    
    return data['X'], data['y'], data['classes']

# ====================== DATA AUGMENTATION ======================
def augment_sequence(sequence, sigma=0.5):
    """Apply Gaussian noise and temporal smoothing"""
    augmented = sequence.copy()
    noise = np.random.normal(0, sigma, augmented.shape)
    augmented += noise
    for j in range(augmented.shape[1]):
        augmented[:, j] = gaussian_filter1d(augmented[:, j], sigma=1)
    return augmented

def augment_dataset(X, y, augment_factor=3):
    """Generate augmented versions with batch alignment"""
    X_aug, y_aug = [], []
    for i in range(len(X)):
        X_aug.append(X[i])
        y_aug.append(y[i])
        for _ in range(augment_factor):
            X_aug.append(augment_sequence(X[i]))
            y_aug.append(y[i])
    return np.array(X_aug), np.array(y_aug)

# ====================== MODEL DEFINITION ======================
def create_model(num_classes):
    model = Sequential([
        Input(shape=(30, 225), name='input_layer'),
        LSTM(64, return_sequences=True, activation='tanh'),
        Dropout(0.3),
        LSTM(128, return_sequences=False, activation='tanh'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ====================== CROSS VALIDATION ======================
def run_kfold_cross_validation(X, y, classes, n_splits=5, epochs=100):
    kfold = KFold(n_splits=n_splits, shuffle=True)
    fold_no = 1
    accuracies = []
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6)
    
    for train_idx, test_idx in kfold.split(X, y):
        logging.info(f"\n====== Fold {fold_no}/{n_splits} ======")
        print(f"\n🚀 Training Fold {fold_no}/{n_splits}")
        
        # Data augmentation
        X_train, y_train = augment_dataset(X[train_idx], y[train_idx])
        X_test, y_test = X[test_idx], y[test_idx]
        
        # Ensure batch alignment
        train_len = len(X_train) - (len(X_train)) % 8
        test_len = len(X_test) - (len(X_test)) % 8
        X_train, y_train = X_train[:train_len], y_train[:train_len]
        X_test, y_test = X_test[:test_len], y_test[:test_len]
        
        model = create_model(num_classes=len(classes))
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=8,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        results = model.evaluate(X_test, y_test, verbose=0)
        accuracies.append(results[1])
        
        logging.info(f"Fold {fold_no} - Accuracy: {results[1]:.4f}")
        print(f"✅ Fold {fold_no} - Val Accuracy: {results[1]:.4f}")
        fold_no += 1
    
    return accuracies

# ====================== MAIN EXECUTION ======================
if __name__ == "__main__":
    try:
        # Load data
        X, y, classes = load_latest_dataset()
        
        # Run K-Fold CV
        start_time = datetime.now()
        logging.info("\n" + "="*50)
        logging.info("Starting K-Fold Cross Validation")
        logging.info(f"Training on {len(classes)} classes: {classes}")
        
        accuracies = run_kfold_cross_validation(X, y, classes)
        
        # Log final metrics
        logging.info("\n=== Final Metrics ===")
        logging.info(f"Mean Accuracy: {np.mean(accuracies):.4f} (±{np.std(accuracies):.4f})")
        
        print("\n📊 Final Validation Metrics")
        print(f"✅ Accuracy: {np.mean(accuracies):.4f} (±{np.std(accuracies):.4f})")
        
        # Train final model
        logging.info("\nTraining final model on all data...")
        print("\n🚀 Training final model on all data...")
        
        X_augmented, y_augmented = augment_dataset(X, y, augment_factor=5)
        final_len = len(X_augmented) - (len(X_augmented) % 8)
        X_augmented, y_augmented = X_augmented[:final_len], y_augmented[:final_len]
        
        final_model = create_model(num_classes=len(classes))
        
        final_model.fit(
            X_augmented, y_augmented,
            epochs=150,
            batch_size=8,
            callbacks=[
                EarlyStopping(monitor='loss', patience=15, restore_best_weights=True),
                ReduceLROnPlateau(monitor='loss', factor=0.2, patience=5)
            ]
        )

        # Save models
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(script_dir, "..", "data")

        # Ensure model directory exists
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        versioned_model_path = os.path.join(script_dir, "..", "data", f"sign_model_{timestamp}.h5")
        final_model.save(versioned_model_path)

        # Save/overwrite the latest model
        latest_model_path = os.path.join(script_dir, "..", "data", "sign_model_latest.h5")

        # Delete old latest model if exists
        if os.path.exists(latest_model_path):
            os.remove(latest_model_path)
            
        # Save new latest model
        final_model.save(latest_model_path)

        logging.info(f"Model saved to: {versioned_model_path}")
        logging.info(f"Latest model saved to: {latest_model_path}")

        print(f"\n💾 Saved versioned model: {versioned_model_path}")
        print(f"🔁 Updated latest model: {latest_model_path}")

    except Exception as e:
        logging.error(f"Error in training: {str(e)}", exc_info=True)
        print(f"❌ Error: {str(e)}")
        raise
