# import the necessary packages
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import argparse
import imutils
import time
import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FACE_DIR = os.path.join(BASE_DIR, "face_detector")
DEFAULT_MODEL = os.path.join(BASE_DIR, "mask_detector.h5")


def load_models(face_dir=DEFAULT_FACE_DIR, model_path=DEFAULT_MODEL):
	# load our serialized face detector model from disk
	prototxtPath = os.path.join(face_dir, "deploy.prototxt")
	weightsPath = os.path.join(face_dir, "res10_300x300_ssd_iter_140000.caffemodel")
	faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)

	# load the face mask detector model from disk
	maskNet = load_model(model_path, compile=False)
	return (faceNet, maskNet)


def detect_and_predict_mask(frame, faceNet, maskNet, min_confidence=0.5):
	# grab the dimensions of the frame and then construct a blob
	# from it
	(h, w) = frame.shape[:2]
	blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224),
		(104.0, 177.0, 123.0))

	# pass the blob through the network and obtain the face detections
	faceNet.setInput(blob)
	detections = faceNet.forward()

	# initialize our list of faces, their corresponding locations,
	# and the list of predictions from our face mask network
	faces = []
	locs = []
	preds = []

	# loop over the detections
	for i in range(0, detections.shape[2]):
		# extract the confidence (i.e., probability) associated with
		# the detection
		confidence = detections[0, 0, i, 2]

		# filter out weak detections by ensuring the confidence is
		# greater than the minimum confidence
		if confidence > min_confidence:
			# compute the (x, y)-coordinates of the bounding box for
			# the object
			box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
			(startX, startY, endX, endY) = box.astype("int")

			# ensure the bounding boxes fall within the dimensions of
			# the frame
			(startX, startY) = (max(0, startX), max(0, startY))
			(endX, endY) = (min(w - 1, endX), min(h - 1, endY))

			# skip boxes that end up empty after clipping (e.g. a face
			# detected mostly outside the frame)
			if endX <= startX or endY <= startY:
				continue

			# extract the face ROI, convert it from BGR to RGB channel
			# ordering, resize it to 224x224, and preprocess it
			face = frame[startY:endY, startX:endX]
			face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
			face = cv2.resize(face, (224, 224))
			face = img_to_array(face)
			face = preprocess_input(face)

			# add the face and bounding boxes to their respective
			# lists
			faces.append(face)
			locs.append((startX, startY, endX, endY))

	# only make a predictions if at least one face was detected
	if len(faces) > 0:
		# for faster inference we'll make batch predictions on *all*
		# faces at the same time rather than one-by-one predictions
		# in the above `for` loop
		faces = np.array(faces, dtype="float32")
		preds = maskNet.predict(faces, batch_size=32, verbose=0)

	# return a 2-tuple of the face locations and their corresponding
	# predictions
	return (locs, preds)


def annotate(frame, locs, preds):
	# loop over the detected face locations and their corresponding
	# predictions and draw them on the frame
	for (box, pred) in zip(locs, preds):
		# unpack the bounding box and predictions
		(startX, startY, endX, endY) = box
		(mask, withoutMask) = pred

		# determine the class label and color we'll use to draw
		# the bounding box and text
		label = "Mask" if mask > withoutMask else "No Mask"
		color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

		# include the probability in the label
		label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

		# display the label and bounding box rectangle on the output
		# frame
		cv2.putText(frame, label, (startX, max(startY - 10, 10)),
			cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
		cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
	return frame


def main():
	ap = argparse.ArgumentParser(
		description="Detect face masks in a webcam stream or a video file.")
	ap.add_argument("-v", "--video",
		help="path to a video file (default: use the webcam)")
	ap.add_argument("-c", "--camera", type=int, default=0,
		help="webcam index to use when --video is not given (default: 0)")
	ap.add_argument("-o", "--output",
		help="save the annotated video to this path (e.g. output.mp4)")
	ap.add_argument("--confidence", type=float, default=0.5,
		help="minimum face-detection confidence (default: 0.5)")
	ap.add_argument("--width", type=int, default=400,
		help="resize frames to this width before processing (default: 400)")
	ap.add_argument("--no-display", action="store_true",
		help="don't open a preview window (useful with --output on a server)")
	ap.add_argument("-m", "--model", default=DEFAULT_MODEL,
		help="path to the trained mask classifier")
	ap.add_argument("-f", "--face", default=DEFAULT_FACE_DIR,
		help="directory containing the face detector model")
	args = ap.parse_args()

	if args.no_display and not args.output:
		ap.error("--no-display needs --output, otherwise nothing is shown or saved")

	(faceNet, maskNet) = load_models(args.face, args.model)

	# open the video source: a file if one was given, otherwise the webcam
	source = args.video if args.video else args.camera
	print("[INFO] starting video stream from {}...".format(
		args.video if args.video else "webcam {}".format(args.camera)))
	cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		raise SystemExit("[ERROR] could not open video source: {}".format(source))

	# a video file is recorded frame-for-frame at its own frame rate. A webcam
	# is recorded at a fixed rate against the clock instead: detection usually
	# runs slower than the camera, so writing at the camera's rate would make
	# the recording play back sped up
	fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 15.0
	if not fps or fps <= 1 or fps > 120:
		fps = 20.0

	writer = None
	snapshot_count = 0

	# loop over the frames from the video stream
	while True:
		(grabbed, frame) = cap.read()

		# the end of a video file (or a disconnected camera)
		if not grabbed:
			break

		# resize the frame so that it has a maximum width of --width pixels
		frame = imutils.resize(frame, width=args.width)

		# detect faces in the frame and determine if they are wearing a
		# face mask or not
		(locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet,
			args.confidence)
		annotate(frame, locs, preds)

		# record the annotated frame if requested
		if args.output:
			if writer is None:
				(h, w) = frame.shape[:2]
				fourcc = cv2.VideoWriter_fourcc(*"mp4v")
				writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))
				if not writer.isOpened():
					raise SystemExit("[ERROR] could not open {} for writing".format(
						args.output))
				record_start = time.time()
				written = 0

			if args.video:
				writer.write(frame)
			else:
				# repeat (or skip) frames so the recording stays in real time
				due = int((time.time() - record_start) * fps) + 1
				while written < due:
					writer.write(frame)
					written += 1

		if args.no_display:
			continue

		# show the output frame
		cv2.imshow("Face Mask Detector (q: quit, s: snapshot)", frame)
		key = cv2.waitKey(1) & 0xFF

		# if the `q` key was pressed, break from the loop
		if key == ord("q"):
			break

		# if the `s` key was pressed, save the current annotated frame
		if key == ord("s"):
			snapshot_count += 1
			path = "snapshot_{}_{}.jpg".format(
				time.strftime("%Y%m%d-%H%M%S"), snapshot_count)
			cv2.imwrite(path, frame)
			print("[INFO] saved {}".format(path))

	# do a bit of cleanup
	cap.release()
	if writer is not None:
		writer.release()
		print("[INFO] saved annotated video to {}".format(args.output))
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
