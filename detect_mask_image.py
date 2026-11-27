# import the necessary packages
from detect_mask_video import (DEFAULT_FACE_DIR, DEFAULT_MODEL, annotate,
	detect_and_predict_mask, load_models)
import argparse
import cv2


def main():
	ap = argparse.ArgumentParser(
		description="Detect face masks in a still image.")
	ap.add_argument("-i", "--image", required=True,
		help="path to the input image")
	ap.add_argument("-o", "--output",
		help="save the annotated image to this path (e.g. result.jpg)")
	ap.add_argument("--confidence", type=float, default=0.5,
		help="minimum face-detection confidence (default: 0.5)")
	ap.add_argument("--no-display", action="store_true",
		help="don't open a preview window")
	ap.add_argument("-m", "--model", default=DEFAULT_MODEL,
		help="path to the trained mask classifier")
	ap.add_argument("-f", "--face", default=DEFAULT_FACE_DIR,
		help="directory containing the face detector model")
	args = ap.parse_args()

	image = cv2.imread(args.image)
	if image is None:
		raise SystemExit("[ERROR] could not read image: {}".format(args.image))

	(faceNet, maskNet) = load_models(args.face, args.model)

	(locs, preds) = detect_and_predict_mask(image, faceNet, maskNet,
		args.confidence)
	annotate(image, locs, preds)

	# print a plain-text summary so results are visible without a window
	print("[INFO] found {} face(s)".format(len(locs)))
	for (box, (mask, withoutMask)) in zip(locs, preds):
		label = "Mask" if mask > withoutMask else "No Mask"
		print("  {:<8} {:6.2f}%  box={}".format(
			label, max(mask, withoutMask) * 100, tuple(int(v) for v in box)))

	if args.output:
		cv2.imwrite(args.output, image)
		print("[INFO] saved annotated image to {}".format(args.output))

	if not args.no_display:
		cv2.imshow("Face Mask Detector (press any key to close)", image)
		cv2.waitKey(0)
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
