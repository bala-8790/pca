import os
import cv2
import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# ==========================================
# 1. Dataset Loading and Preprocessing
# ==========================================
def load_dataset(data_dir, target_size=(100, 100)):
    images = []
    labels = []
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Error: The directory '{data_dir}' does not exist.")

    subject_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    
    for label, subject in enumerate(subject_dirs):
        subject_path = os.path.join(data_dir, subject)
        for img_name in os.listdir(subject_path):
            img_path = os.path.join(subject_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img_resized = cv2.resize(img, target_size)
                img_vector = img_resized.flatten()
                images.append(img_vector)
                labels.append(label)
                
    Face_Db = np.array(images).T 
    return Face_Db, np.array(labels), subject_dirs

# ==========================================
# 2. PCA & Eigenface Generation
# ==========================================
def perform_pca(Face_Db_train, k):
    mn, p = Face_Db_train.shape
    M = np.mean(Face_Db_train, axis=1, keepdims=True)
    Delta = Face_Db_train - M
    C = np.dot(Delta.T, Delta)
    
    eigenvalues, eigenvectors = eigh(C)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    Psi = sorted_eigenvectors[:, :k]
    Phi = np.dot(Delta, Psi)
    Phi = Phi / np.linalg.norm(Phi, axis=0)
    signatures = np.dot(Phi.T, Delta)
    
    return M, Phi, signatures.T

# ==========================================
# 3. Robust Imposter Testing (Distance Based)
# ==========================================
# ==========================================
# 3. Updated Imposter Testing Function
# ==========================================
def test_imposter(image_path, M, Phi, ann_model, subject_names, train_signatures, threshold=3000, target_size=(100, 100)):
    print(f"\n--- Testing Imposter Image: {os.path.basename(image_path)} ---")
    
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("❌ Error: Could not find or read the image.")
        return

    img_resized = cv2.resize(img, target_size)
    img_vector = img_resized.flatten().reshape(-1, 1)
    
    # Mean Zero Alignment and Signature Projection
    img_aligned = img_vector - M
    signature = np.dot(Phi.T, img_aligned).T
    
    # --- THE FIX: Calculate Euclidean Distance ---
    # Find the distance between the imposter signature and ALL training signatures
    distances = np.linalg.norm(train_signatures - signature, axis=1)
    min_distance = np.min(distances) # Get the distance to the closest match
    
    print(f"Minimum Distance to known faces: {min_distance:.2f}")
    
    # If the distance is greater than our threshold, it's an imposter
    if min_distance > threshold:
        print("🚨 RESULT: IMPOSTER DETECTED (Face is too far from enrolled data) 🚨")
    else:
        # If it passes the distance check, let the ANN predict who it is
        probabilities = ann_model.predict_proba(signature)[0]
        max_prob = np.max(probabilities)
        predicted_idx = np.argmax(probabilities)
        print(f"✅ RESULT: Recognized as Enrolled Subject -> {subject_names[predicted_idx]} with {max_prob*100:.2f}% confidence.")
# ==========================================
# 4. Main Execution
# ==========================================
def main():
    dataset_path = r"C:\Users\Bala Mahendra Varma\Downloads\dataset\dataset\faces"
    imposter_path = r"C:\Users\Bala Mahendra Varma\Downloads\dataset\dataset\faces\imposter.jpg"
    
    print(f"Loading training dataset from: {dataset_path}")
    try:
        Face_Db, labels, subject_names = load_dataset(dataset_path)
    except FileNotFoundError as e:
        print(e)
        return

    if Face_Db.size == 0:
        print(f"\n❌ ERROR: No images were loaded.")
        return

    print(f"Successfully loaded {Face_Db.shape[1]} images across {len(subject_names)} subjects.")
    
    X_train, X_test, y_train, y_test = train_test_split(
        Face_Db.T, labels, test_size=0.40, random_state=42, stratify=labels
    )
    
    Face_Db_train = X_train.T 
    k_values = [5, 10, 20, 30, 40, 50]
    accuracies = []

    print("\nTraining scaled ANN and evaluating across different 'k' values...")
    for k in k_values:
        M, Phi, train_signatures = perform_pca(Face_Db_train, k)
        X_test_aligned = X_test.T - M
        test_signatures = np.dot(Phi.T, X_test_aligned).T
        
        # --- NEW: Standardize features to boost accuracy ---
        scaler = StandardScaler()
        train_signatures_scaled = scaler.fit_transform(train_signatures)
        test_signatures_scaled = scaler.transform(test_signatures)
        
        ann = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1500, random_state=42)
        ann.fit(train_signatures_scaled, y_train)
        
        y_pred = ann.predict(test_signatures_scaled)
        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)
        print(f"Accuracy with k={k}: {acc * 100:.2f}%")

    # Display the comparative graph
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, accuracies, marker='o', linestyle='-', color='b')
    plt.title("Face Recognition Accuracy vs. Number of Eigenfaces (k) [Scaled]")
    plt.xlabel("Number of Eigenfaces (k)")
    plt.ylabel("Classification Accuracy")
    plt.grid(True)
    plt.show(block=False) 
    plt.pause(2) 

    # ==========================================
    # Final Step: Execute Distance-Based Imposter Test
    # ==========================================
    # ==========================================
    # Final Step: Execute Imposter Test
    # ==========================================
    best_k = 50 
    M_final, Phi_final, train_signatures_final = perform_pca(Face_Db_train, best_k)
    
    final_ann = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)
    final_ann.fit(train_signatures_final, y_train)
    
    # --- UPDATED: Passing train_signatures_final to the function ---
    # Note: You may need to adjust the threshold=3000 up or down depending on the output
    test_imposter(imposter_path, M_final, Phi_final, final_ann, subject_names, train_signatures_final, threshold=3000)
    
    plt.show() 

if __name__ == "__main__":
    main()
