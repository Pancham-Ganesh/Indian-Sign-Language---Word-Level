# src/predict_api.py
import os
import json
import cv2
import numpy as np
from flask import Flask, request, jsonify
import mediapipe as mp
import tensorflow as tf
import tempfile
import logging
import time
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

app = Flask(__name__)

# Configuration paths
script_dir = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(script_dir, "..", "config")
MODEL_DIR = os.path.join(script_dir, "..", "data")

# Ensure config directory exists
os.makedirs(CONFIG_DIR, exist_ok=True)

# Default configuration
DEFAULT_CONFIG = {
    "model_file": "sign_model_latest.h5",
    "classes": ["Hello", "Alright", "Good_Afternoon", "How_are_you", "Good_Morning"],
    "sequence_length": 30,
    "min_confidence": 0.5
}

def load_config() -> Dict:
    """Load configuration from file or create default"""
    config_path = os.path.join(CONFIG_DIR, "config.json")
    try:
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f)
                # Validate config
                if not all(key in config for key in DEFAULT_CONFIG.keys()):
                    raise ValueError("Invalid config format")
                return config
    except Exception as e:
        logging.warning(f"Failed to load config: {e}. Using defaults.")

    # Create default config if none exists
    with open(config_path, 'w') as f:
        json.dump(DEFAULT_CONFIG, f, indent=2)
    return DEFAULT_CONFIG

# Load configuration
config = load_config()
CLASS_NAMES = config["classes"]
MODEL_PATH = os.path.join(MODEL_DIR, config["model_file"])
SEQUENCE_LENGTH = config["sequence_length"]
MIN_CONFIDENCE = config["min_confidence"]

logging.info(f"Loaded configuration: {config}")

# Load model
def load_model() -> tf.keras.Model:
    """Load and validate the trained model"""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        
        # Verify model output matches class count
        expected_output = len(CLASS_NAMES)
        actual_output = model.output_shape[-1]  # Get from model directly
        
        if actual_output != expected_output:
            raise ValueError(
                f"Model expects {actual_output} outputs but config has {expected_output} classes"
            )
            
        # Print model summary for debugging
        model.summary(print_fn=lambda x: logging.info(x))
        
        return model
    except Exception as e:
        logging.error(f"Model loading failed: {e}")
        raise

model = load_model()
logging.info(f"Model loaded successfully from {MODEL_PATH}")

# Mediapipe setup
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def mediapipe_detection(image: np.ndarray, model) -> Any:
    """Process image with MediaPipe Holistic model"""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return results

def extract_keypoints(results) -> np.ndarray:
    """Extract and concatenate pose and hand landmarks"""
    pose = (
        np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten()
        if results.pose_landmarks else np.zeros(33*3)
    )
    lh = (
        np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks else np.zeros(21*3)
    )
    rh = (
        np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks else np.zeros(21*3)
    )
    return np.concatenate([pose, lh, rh])

def normalize_sequence_length(sequence: List[np.ndarray], length: int) -> np.ndarray:
    """Normalize sequence to fixed length by padding or downsampling"""
    seq = np.array(sequence)
    if len(seq) < length:
        pad = np.repeat(seq[-1][np.newaxis, :], length - len(seq), axis=0)
        seq = np.vstack([seq, pad])
        logging.debug(f"Padded sequence from {len(sequence)} to {length}")
    else:
        idx = np.linspace(0, len(seq)-1, length).astype(int)
        seq = seq[idx]
        logging.debug(f"Downsampled sequence from {len(sequence)} to {length}")
    return seq

def process_video(video_path: str) -> np.ndarray:
    """Process video file into normalized keypoint sequence"""
    logging.info(f"Processing video: {video_path}")
    frames = []
    missing_landmarks = 0
    stats = {
        'total_frames': 0,
        'processed_frames': 0,
        'processing_time': 0
    }

    try:
        start_time = time.time()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Unable to open video file")

        stats['total_frames'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logging.info(f"Total frames: {stats['total_frames']}")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame is None or np.sum(frame) == 0:
                logging.warning(f"Empty frame at index {len(frames)}")
                continue

            results = mediapipe_detection(frame, holistic)
            keypoints = extract_keypoints(results)

            # Validate keypoints
            if keypoints.shape[0] != 225:
                logging.warning(f"Invalid keypoints shape: {keypoints.shape}")
                continue

            if np.count_nonzero(keypoints) == 0:
                missing_landmarks += 1
                logging.debug("No landmarks detected")

            frames.append(keypoints)
            stats['processed_frames'] += 1

        if len(frames) == 0:
            raise ValueError("No valid frames with landmarks found")

        normalized_seq = normalize_sequence_length(frames, SEQUENCE_LENGTH)
        stats['processing_time'] = time.time() - start_time
        
        logging.info(
            f"Processed {stats['processed_frames']}/{stats['total_frames']} frames. "
            f"Missing landmarks: {missing_landmarks}. "
            f"Time: {stats['processing_time']:.2f}s"
        )
        
        return normalized_seq

    finally:
        cap.release()

def format_predictions(predictions: np.ndarray) -> Dict:
    """Format model predictions into structured response"""
    # Get top prediction
    top_idx = np.argmax(predictions)
    top_class = CLASS_NAMES[top_idx]
    top_confidence = float(predictions[top_idx])
    
    # Prepare detailed predictions
    all_predictions = {
        name: float(prob) for name, prob in zip(CLASS_NAMES, predictions)
    }
    
    # Prepare response
    response = {
        'predicted_action': top_class,
        'confidence': top_confidence,
        'all_predictions': all_predictions,
        'success': True
    }
    
    # Add warning if confidence is low
    if top_confidence < MIN_CONFIDENCE:
        response['warning'] = f"Low confidence ({top_confidence:.2f} < {MIN_CONFIDENCE})"
    
    return response

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided', 'success': False}), 400
    
    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'Empty file', 'success': False}), 400

    logging.info(f"Processing file: {file.filename}")
    
    # Save to temporary file
    try:
        with tempfile.NamedTemporaryFile(suffix=".mov", delete=False) as tmp:
            temp_path = tmp.name
            file.save(temp_path)
    except Exception as e:
        logging.error(f"File save failed: {e}")
        return jsonify({'error': 'File processing failed', 'success': False}), 500

    try:
        # Process video
        sequence = process_video(temp_path)
        
        # Prepare model input
        model_input = np.expand_dims(sequence, axis=0)
        logging.debug(f"Model input shape: {model_input.shape}")
        
        # Make prediction
        start_time = time.time()
        raw_predictions = model.predict(model_input)[0]
        logging.info(f"Prediction completed in {time.time() - start_time:.2f}s")
        
        # Format response
        response = format_predictions(raw_predictions)
        return jsonify(response)

    except Exception as e:
        logging.error(f"Prediction failed: {e}", exc_info=True)
        return jsonify({
            'error': str(e),
            'success': False
        }), 500
        
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/config', methods=['GET'])
def get_config():
    """Return current configuration"""
    return jsonify({
        'classes': CLASS_NAMES,
        'model': os.path.basename(MODEL_PATH),
        'sequence_length': SEQUENCE_LENGTH,
        'min_confidence': MIN_CONFIDENCE
    })

if __name__ == "__main__":
    logging.info(f"Starting server with {len(CLASS_NAMES)} classes: {CLASS_NAMES}")
    app.run(host='0.0.0.0', port=5000)