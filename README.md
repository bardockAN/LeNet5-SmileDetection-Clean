# 😊 LeNet5 Smile Detection

Real-time smile detection using LeNet5 Convolutional Neural Network and OpenCV face detection.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Features

- **Real-time Detection**: 30+ FPS smile detection from webcam
- **High Accuracy**: ~88% accuracy on validation dataset  
- **Optimized Response**: Fast and smooth detection with anti-flickering
- **Visual Feedback**: Color-coded bounding boxes (Green=Smiling, Red=Not Smiling)
- **Confidence Display**: Shows model confidence percentage

## 🚀 Quick Start

### Prerequisites
- Python 3.8+ (recommended 3.9-3.12)
- Webcam (built-in or USB)
- 4GB+ RAM

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/bardockAN/LeNet_SmileDetection.git
cd LeNet_SmileDetection
```

2. **Create virtual environment**
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the application**
```bash
python detect_smile.py -c haarcascade_frontalface_default.xml -m output/lenet_model.h5
```

## 🎮 Usage

1. Run the command above
2. A window titled "Face" will open showing your webcam feed
3. **Smile** → Green bounding box appears 😊
4. **Don't smile** → Red bounding box appears 😐
5. Press **'q'** to quit

## 📊 Performance

- **Accuracy**: ~88% on validation set
- **Speed**: 30-37 FPS real-time processing
- **Response Time**: <100ms detection latency
- **Model Size**: ~477KB (.h5 file)

## 🧠 Model Architecture

**LeNet5 Convolutional Neural Network:**
- Input: 32×32 grayscale images
- Conv2D layers: 4, 8, 16 filters
- Dense layers: 120 neurons → Binary classification
- Activation: ReLU, Sigmoid (output)
- Training: ~90% accuracy, Validation: ~88% accuracy

## 🛠️ Development

### Training Your Own Model
```bash
python train_model.py
# or use Jupyter notebook
jupyter notebook train_model.ipynb
```

### Key Dependencies
- `tensorflow==2.16.1` - Deep learning framework
- `opencv-python>=4.8.0` - Computer vision operations
- `numpy>=1.24.3` - Numerical computations

## 🐛 Troubleshooting

**Camera not found:**
```bash
python -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'Error')"
```

**TensorFlow not found:**
```bash
pip install tensorflow==2.16.1
```

**Model file missing:**
Ensure `output/lenet_model.h5` exists in the project directory.

## 📁 Project Structure

```
LeNet_SmileDetect/
├── detect_smile.py                     # Main application script
├── train_model.py                      # Model training script  
├── haarcascade_frontalface_default.xml # Haar cascade for face detection
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── run.md                              # Detailed setup guide
├── output/lenet_model.h5              # Trained LeNet5 model
└── dataset/SMILEs/                    # Training dataset
```

## 🙏 Acknowledgments & Reference

- **Original Reference**: https://github.com/meng1994412/Smile_Detection
- LeNet5 architecture by Yann LeCun
- OpenCV Haar Cascades for face detection
- TensorFlow/Keras for deep learning framework

## 📞 Support

Check [run.md](run.md) for detailed setup instructions.

If you encounter issues:
1. Search existing [GitHub Issues](https://github.com/bardockAN/LeNet_SmileDetection/issues)
2. Create a new issue with detailed description

---

⭐ **Star this repository if you found it helpful!**

Made with ❤️ by [bardockAN](https://github.com/bardockAN)

## Language / Packages Used
* Python 3.7
* [OpenCV](https://opencv.org/opencv-4-5-5/) 4.5.5
* [keras](https://keras.io/) 2.7.0
* [Imutils](https://github.com/jrosebr1/imutils)
* [NumPy](http://www.numpy.org/)

## Approaches
The dataset, named SMILES, comes from Daniel Hromada (check [reference](https://github.com/hromi/SMILEsmileD)) (~8000 images) and WIKI (check [reference](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki)) (~5000 images). There are totol 13,000 images in the dataset, where each image has a dimension of 64x64. And the images in the dataset are tightly cropped around the face. Data from GitHub open-source had been labed and resized but from WIKI has not. The data from WIKI has been resized, labeled again and mixtured with data from GitHub open-source.

[//]: # (Image References)

[image1]: ./dataset/SMILEs/positives/positives/2.jpg
[image2]: ./dataset/SMILEs/positives/positives/4.jpg
[image3]: ./dataset/SMILEs/positives/positives/6.jpg
[image4]: ./dataset/SMILEs/positives/positives/8.jpg
[image5]: ./dataset/SMILEs/positives/positives/10.jpg
[image6]: ./dataset/SMILEs/negatives/negatives/1.jpg
[image7]: ./dataset/SMILEs/negatives/negatives/3.jpg
[image8]: ./dataset/SMILEs/negatives/negatives/5.jpg
[image9]: ./dataset/SMILEs/negatives/negatives/7.jpg
[image10]: ./dataset/SMILEs/negatives/negatives/9.jpg
[train-plot]: ./output/train_plot.PNG
[evaluation]: ./output/evaluation.PNG

The Figure 1 shows some examples of smiling image, and Figure 2 shows some example of not smiling image.

![alt text][image1]
![alt text][image2]
![alt text][image3]
![alt text][image4]
![alt text][image5]

Figure 1: Positive example of the dataset (smiling).

![alt text][image6]
![alt text][image7]
![alt text][image8]
![alt text][image9]
![alt text][image10]

Figure 2: Negative example of the dataset (not smiling).

## Results
### Build the LeNet architecture from scratch
The LeNet architecture can be found in `lenet.py` inside `pipeline/nn/conv/` directory. The input to the model includes dimensions of the image (height, width, the depth), and number of classes. In this project, the input would be (width = 32, height = 32, depth = 1, classes = 2).

Table 1 demonstrates the architecture of LeNet. The activation layer is not shown in the table, which should be one after each `CONV` layer. The `ReLU` activation function is used in the project.

| Layer Type  | Output Size  | Filter Size / Stride |
| ----------- | :----------: | -------------------: |
| Input Image | 32 x 32 x 1  |                      |
| CONV        | 28 x 28 x 4  |        5 x 5, K = 4  |
| CONV        | 24 x 24 x 8  |        5 x 5, K = 8  |
| POOL        | 12 x 12 x 16 |               2 x 2  |
| CONV        |  8 x 8 x 16  |        5 x 5, K = 16 |
| POOL        |  4 x 4 x 16  |               2 x 2  |
| FC          |     120      |                      |
| Dropout     |  0.2 (20%)   |                      |
| softmax     |      2       |                      |

Table 1: Summary of the LeNet architecture.

### Train the Smile CNN
The `train_model.py` is used for the training process. The weighted model will be saved after training ([chere here](https://github.com/meng1994412/Smile_Detection/blob/master/output/lenet.hdf5)).The saved model can be used for detecting smile in real-time later.

Figure 3 shows the plot of loss and accuracy for the training and validation set. As we can see from the figure, validation loss past 6th epoch starts to stagnate. Further training past 20th epoch may result in overfitting. Implement data augmentation on training set would be a good future "next-step" plan.

![alt text][train-plot]

Figure 3: Plot of loss and accuracy for the training and validation set.

Figure 4 illustrates the evaluation of the network, which obtains about 90% classification accuracy on validation set.

![alt text][evaluation]

Figure 4: Evaluation of the network.

### Run the Smile CNN in real-time
