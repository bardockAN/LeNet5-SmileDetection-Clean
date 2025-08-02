# python detect_smile.py -c haarcascade_frontalface_default.xml -m output
# import packages

# Try different import methods for TensorFlow/Keras compatibility
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import img_to_array
    from tensorflow.keras.models import load_model
except ImportError:
    try:
        from keras.preprocessing.image import img_to_array
        from keras.models import load_model
    except ImportError:
        print("Error: TensorFlow/Keras not found. Please install: pip install tensorflow")
        exit(1)

import numpy as np
import argparse
import imutils
import cv2
from collections import deque

# Smoothing buffer for stable predictions - OPTIMIZED FOR SPEED
prediction_buffer = deque(maxlen=5)  # Giảm từ 15 xuống 5 (phản hồi nhanh hơn)
stable_threshold = 0.6  # Giảm từ 0.7 xuống 0.6 (dễ thay đổi hơn)
hysteresis_margin = 0.1  # Giảm từ 0.15 xuống 0.1 (ít trễ hơn)
# Global state tracking
previous_stable_state = False

# construct agrument parser and parse the argument
ap = argparse.ArgumentParser()
ap.add_argument("-c", "--cascade", required = True,
    help = "path to where the face cascade resides")
ap.add_argument("-m", "--model", required = True,
    help = "path to pre-trained smile detector CNN")
ap.add_argument("-v", "--video",
    help = "path to the (optional) video file")
args = vars(ap.parse_args())

# load the face detector cascade and smile detector CNN
detector = cv2.CascadeClassifier(args["cascade"])
model = load_model(args["model"])

# if a video path was not supplied, grab the reference to the webcam
if not args.get("video", False):
    camera = cv2.VideoCapture(0)

# otherwise, load the video
else:
    camera = cv2.VideoCapture(args["video"])

# keep looping
while True:
    # grab the current frame
    (grabbed, frame) = camera.read()

    # if we are viewing a video and we did not grab a frame,
    # then we have reached the end of the video
    if args.get("video") and not grabbed:
        break

    # reszie the frame, convert it to grayscale, then clone the
    # original frame so we can draw on it later in the program
    frame = imutils.resize(frame, width = 400)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frameClone = frame.copy()

    # detect faces in the input frame, then clone the frame so
    # that we can draw on it
    rects = detector.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5,
            minSize = (36, 36), flags = cv2.CASCADE_SCALE_IMAGE)

    for (fX, fY, fW, fH) in rects:
        # extract the ROI of the face from the grayscale image,
        # resize it to a fixed 28x28 pixels, and then prepare the
        # ROI for classification via CNN
        roi = gray[fY: fY + fH, fX: fX + fW]
        roi = cv2.resize(roi, (32, 32))
        roi = roi.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis = 0)

        # determine the probabilities of both "smiling" and "not similing"
        # then set the label accordingly
        (notSmiling, smiling) = model.predict(roi)[0]
        
        # Hysteresis logic: Different thresholds based on previous state - FASTER RESPONSE
        if previous_stable_state:  # Was smiling
            threshold = 0.35  # Tăng từ 0.3 lên 0.35 (dễ mất nụ cười hơn)
        else:  # Was not smiling
            threshold = 0.45  # Giảm từ 0.5 xuống 0.45 (dễ có nụ cười hơn)
        
        # Add current prediction to buffer
        is_smiling_raw = smiling > threshold
        prediction_buffer.append(is_smiling_raw)
        
        # Calculate smoothed prediction (majority vote with FASTER response)
        if len(prediction_buffer) >= 2:  # Chỉ cần 2 dự đoán thay vì 5 (nhanh hơn)
            smiling_votes = sum(prediction_buffer)
            total_votes = len(prediction_buffer)
            vote_ratio = smiling_votes / total_votes
            
            # Faster decision making
            if vote_ratio >= stable_threshold:
                is_smiling_stable = True
            elif vote_ratio <= (1 - stable_threshold):
                is_smiling_stable = False
            else:
                # In uncertain zone, favor immediate change for responsiveness
                is_smiling_stable = is_smiling_raw  # Use raw prediction instead of previous state
        else:
            is_smiling_stable = is_smiling_raw  # Use raw prediction for immediate response
        
        # Update previous state
        previous_stable_state = is_smiling_stable
        
        # Display result with confidence - ENHANCED RESPONSIVENESS
        confidence = smiling * 100
        buffer_info = f"({len(prediction_buffer)}/5)"  # Show buffer status
        
        if is_smiling_stable:
            label = f"Smiling {confidence:.1f}% {buffer_info}"
            color = (0, 255, 0)  # Green for smiling
        else:
            label = f"Not Smiling {confidence:.1f}% {buffer_info}"
            color = (0, 0, 255)  # Red for not smiling

        # display the label and bounding box rectangle on the output frame
        cv2.putText(frameClone, label, (fX, fY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frameClone, (fX, fY), (fX + fW, fY + fH), color, 2)

    # show our detected faces along with smiling/not smiling labels
    cv2.imshow("Face", frameClone)

    # if 'q' key is pressed, stop the loop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# cleanup the camera and close any open windows
camera.release()
cv2.destroyAllWindows()
