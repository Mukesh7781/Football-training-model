Soccer Action Recognition Using CNN and LSTM

1\. Project Title



Soccer Action Recognition Using CNN and LSTM



2\. Abstract



This project presents a video-based soccer action recognition system using a Convolutional Neural Network (CNN) combined with a Long Short-Term Memory (LSTM) network. The system classifies soccer actions such as Penalty and Juggling from short video clips. Spatial features are extracted using a pre-trained MobileNetV2 model, while temporal dependencies are learned using an LSTM network. The proposed approach demonstrates high accuracy and supports live video-based prediction with visualization.



3\. Problem Statement



Recognizing sports actions from videos is challenging due to complex motion patterns and temporal dependencies. Traditional image-based methods fail to capture motion dynamics effectively. This project aims to develop a deep learning-based system capable of recognizing soccer actions from video clips by leveraging both spatial and temporal information.



4\. Objectives



To design a video-based soccer action recognition system



To extract spatial features using a pre-trained CNN



To model temporal patterns using LSTM



To classify soccer actions accurately



To visualize predictions on video input



5\. Scope of the Project



The system focuses on video-level action classification for soccer-related actions. It is suitable for academic demonstrations and can be extended for real-time sports analytics, player training systems, and intelligent video analysis applications.



6\. Dataset Description



Type: Public soccer action video dataset



Classes Used:



Soccer Juggling



Soccer Penalty



Number of Videos:



Juggling: ~110 videos



Penalty: ~102 videos



Format: .avi



Clip Length: Short action-based clips



Structure:



dataset\_video/

&nbsp;├── SoccerJuggling/

&nbsp;└── SoccerPenalty/



7\. Methodology

7.1 System Architecture

Video Input

&nbsp;  ↓

Frame Extraction (16 frames per video)

&nbsp;  ↓

CNN (MobileNetV2 – Feature Extraction)

&nbsp;  ↓

LSTM (Temporal Learning)

&nbsp;  ↓

Dense Layer + Softmax

&nbsp;  ↓

Action Prediction



7.2 CNN (Spatial Feature Extraction)



MobileNetV2 pre-trained on ImageNet is used



Extracts high-level spatial features from each frame



CNN weights are frozen to reduce overfitting



7.3 LSTM (Temporal Modeling)



LSTM processes sequences of frame-level features



Captures motion and temporal dependencies



Improves action discrimination



7.4 Classification



Final Dense layer uses Softmax activation



Outputs probability distribution over action classes



Loss function: Categorical Crossentropy



8\. Software \& Hardware Requirements

Software Requirements



Python 3.9+



TensorFlow



OpenCV



NumPy



Scikit-learn



Matplotlib



Seaborn



Hardware Requirements



Minimum 8 GB RAM



CPU-based system (GPU optional)



9\. Environment Setup

9.1 Create Virtual Environment

python -m venv venv





Activate environment (Windows):



venv\\Scripts\\activate



9.2 Install Dependencies

pip install tensorflow opencv-python numpy scikit-learn matplotlib seaborn



10\. Implementation Steps \& Commands

Step 1: Feature Extraction

python feature\_extraction\_video.py





Purpose:

Extract CNN features from video frames and save them as NumPy arrays.



Step 2: Model Training

python train\_lstm.py





Purpose:

Train the LSTM model using extracted features with an 80:20 train-test split.



Step 3: Model Evaluation

python evaluate.py





Purpose:

Generate confusion matrix and classification report.



Step 4: Live Video Prediction

python visualize\_prediction.py





Purpose:

Randomly selects a video from the dataset and displays prediction overlay on the video.



11\. Results



Test Accuracy: 100%



Confusion Matrix: Perfect classification observed



Prediction Output: Correct action label with confidence score



High accuracy is achieved due to clean data, limited classes, and effective spatial–temporal modeling.



12\. Explanation of High Accuracy



Binary classification problem



Well-separated action classes



Pre-trained CNN feature extractor



Clean and balanced dataset



This result is expected and acceptable for an academic project.



13\. Applications



Sports training systems



Player performance analysis



Intelligent video surveillance



Sports analytics platforms



14\. Limitations



Limited to two action classes



Video-level prediction only



Tested on a single dataset



15\. Future Scope



Add more soccer actions (pass, shot, corner)



Implement sliding-window prediction



Use larger datasets (UCF101, SoccerNet)



Integrate real-time webcam inference



Experiment with Transformers or 3D CNNs



16\. Conclusion



This project successfully demonstrates a CNN–LSTM-based video action recognition system for soccer actions. The approach effectively combines spatial and temporal learning and achieves high classification accuracy. The system can be extended further for real-world sports analytics applications.



17\. Acknowledgment



The authors would like to thank the project guide and institution for their guidance and support throughout the development of this project.

