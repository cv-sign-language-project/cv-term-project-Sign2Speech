# 👐 Sign2Speech Project

This project utilizes MediaPipe and a **PyTorch Transformer** model to enable the real-time translation of **100 American Sign Language (ASL)** words from a live webcam feed.

-----

## ✨ Key Features

  * **Real-time Sign Detection:** Extracts 27 essential hand and pose keypoints from a webcam using MediaPipe.
  * **Deep Learning Translation:** Employs a **PyTorch Transformer** model for robust keypoint sequence-to-text translation.
  * **100-Word Vocabulary:** Capable of recognizing 100 core ASL words based on the WLASL processed dataset.

-----

## 🏁 Prerequisites (Dependencies)

Install the necessary core libraries required to run this project.

```bash
pip install torch opencv-python mediapipe numpy matplotlib tqdm
```

-----

## 🚀 How to Run

### 1\. Prepare the Dataset

1.  **Download:** Obtain the data from the [**WLASL Processed Kaggle Dataset**](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed).

2.  **Unzip & Place:** Unzip the downloaded files and place them inside the `datasets/` folder.

3.  **Folder Structure:** The final project structure must look like this:

    ```
    /your_project_folder
        |- /datasets
        |   |- /videos
        |   |- nslt_100.json
        |   |- wlasl_class_list.txt
        |   |- missing.txt
        |- preprocess_dataset_100.py
        |- train.py
        |- realtime_inference.py
        |- model.py
        |- dataset.py
    ```

### 2\. (Step 1) Data Preprocessing

Run the script to convert the original video files into standardized **27-keypoint sequences** (`.npy` files).

```bash
python preprocess_dataset_100.py
```

  * **Output:**
      * `datasets/videos_npy`: All `.npy` keypoint files are saved into 100 class-specific folders.
      * `datasets/videos_visualized_samples`: One visualization sample video is saved per class for verification.

### 3\. (Step 2) Model Training

Run the training script on the preprocessed `.npy` files.

```bash
python train.py
```

  * **Output:**
      * `outputs/best_model.pth`: The model weights achieving the highest validation accuracy are saved.
      * `outputs/loss_accuracy_graph.png`: A graph visualizing training/validation loss and accuracy over epochs is saved.
      * `outputs/sample_*.mp4`: 10 validation sample videos (showing the keypoint skeleton + model prediction) are saved.

### 4\. (Step 3) Real-time Inference

Start the real-time webcam inference using the trained `best_model.pth`.

```bash
python realtime_inference.py
```

### 5. (Step 4) Text-to-Speech (TTS) Integration (Future Feature)
The next step is to integrate a Text-to-Speech library (e.g., pyttsx3 or Google Text-to-Speech API) into the realtime_inference.py script. This feature will automatically vocalize the translated ASL word, completing the Sign2Speech loop.

Goal: The translated sign (e.g., "HELLO") will be instantly spoken aloud.

Code Update Required: Modifications to the realtime_inference.py script to call the TTS engine with the predicted word.
