# src/extract_landmarks.py
import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime
from tqdm import tqdm

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    """Convert image color space and process with MediaPipe"""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def extract_keypoints(results):
    """Extract and flatten pose and hand landmarks"""
    pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]) if results.pose_landmarks else np.zeros((33, 3))
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]) if results.left_hand_landmarks else np.zeros((21, 3))
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]) if results.right_hand_landmarks else np.zeros((21, 3))
    return np.concatenate([pose.flatten(), lh.flatten(), rh.flatten()])

def normalize_sequence_length(sequence, target_length=30):
    """Normalize sequence to target length using padding or interpolation"""
    seq = np.array(sequence)
    if len(seq) < target_length:
        # Pad with last frame if sequence is too short
        pad = np.repeat(seq[-1][np.newaxis, :], target_length - len(seq), axis=0)
        seq = np.vstack([seq, pad])
    else:
        # Downsample if sequence is too long
        idx = np.linspace(0, len(seq) - 1, target_length).astype(int)
        seq = seq[idx]
    return seq

def process_videos(video_folder, class_name="Unknown", sequence_length=30):
    """Process all videos in a folder and extract landmarks"""
    video_files = [f for f in os.listdir(video_folder) if f.endswith((".MOV", ".mp4"))]
    sequences = []
    stats = []

    print(f"\n🔍 Processing {len(video_files)} videos for class: {class_name}")

    for filename in tqdm(video_files, desc=f"Processing {class_name}"):
        video_path = os.path.join(video_folder, filename)
        cap = cv2.VideoCapture(video_path)
        frames = []
        missing_landmarks = 0
        frame_count = 0

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                _, results = mediapipe_detection(frame, holistic)
                keypoints = extract_keypoints(results)

                if np.count_nonzero(keypoints) == 0:
                    missing_landmarks += 1

                frames.append(keypoints)
        
        cap.release()

        # Normalize sequence length
        frames = normalize_sequence_length(frames, sequence_length)
        
        # Calculate statistics
        seq_stats = {
            "filename": filename,
            "original_frames": frame_count,
            "missing_landmarks": missing_landmarks,
            "std_dev": np.std(frames),
            "min_val": np.min(frames),
            "max_val": np.max(frames)
        }
        stats.append(seq_stats)
        sequences.append(frames)

    # Print summary for the class
    print(f"\n📊 Class: {class_name} Summary")
    print(f"✅ Processed {len(sequences)} sequences")
    print(f"📦 Final shape: {np.array(sequences).shape}")
    print(f"⚠️  Total frames with missing landmarks: {sum(s['missing_landmarks'] for s in stats)}")
    
    return np.array(sequences), stats

def save_data(X, y, classes, output_dir):
    """Save processed data with timestamp"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"landmarks_{timestamp}.npz")
    
    np.savez(output_path, X=X, y=y, classes=classes)
    
    # Save statistics
    stats_path = os.path.join(output_dir, f"processing_stats_{timestamp}.txt")
    with open(stats_path, 'w') as f:
        f.write(f"Dataset created at: {timestamp}\n")
        f.write(f"Total sequences: {len(X)}\n")
        f.write(f"Shape: {X.shape}\n")
        f.write("\nClass distribution:\n")
        for i, class_name in enumerate(classes):
            f.write(f"{class_name}: {sum(y == i)}\n")
    
    print(f"\n💾 Saved data to: {output_path}")
    print(f"📊 Statistics saved to: {stats_path}")

if __name__ == "__main__":
    # Configuration
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_data_path = os.path.join(script_dir, "..", "data")
    output_dir = os.path.join(base_data_path, "landmarks")
    
    # Define classes to process
    classes = ["Hello", "Alright", "Good_Afternoon", "How_are_you", "Good_Morning"]  # Add more classes as needed
    
    # Process each class
    all_sequences = []
    all_labels = []
    all_stats = []

    for class_idx, class_name in enumerate(classes):
        class_path = os.path.join(base_data_path, class_name)
        sequences, stats = process_videos(class_path, class_name=class_name)
        all_sequences.append(sequences)
        all_labels.extend([class_idx] * len(sequences))
        all_stats.extend(stats)

    # Combine data
    X = np.concatenate(all_sequences)
    y = np.array(all_labels)
    
    # Save processed data
    save_data(X, y, classes, output_dir)
    
    # Final summary
    print("\n🎉 Processing complete!")
    print(f"📦 Final dataset shape: {X.shape}")
    print(f"🔢 Class distribution:")
    for i, class_name in enumerate(classes):
        print(f"  {class_name}: {sum(y == i)} sequences")