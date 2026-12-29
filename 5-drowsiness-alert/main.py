"""Webcam par aankhein kuch der tak na dikhen to alert. Band karne ke liye q."""
import cv2

LIMIT_SECONDS = 1.5

def load(name):
    return cv2.CascadeClassifier(cv2.data.haarcascades + name)

FACE = load("haarcascade_frontalface_default.xml")
EYES = load("haarcascade_eye_tree_eyeglasses.xml")

def eyes_state(frame):
    """'open', 'closed' ya 'no face' return karta hai."""
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = FACE.detectMultiScale(gray, 1.2, 5, minSize=(120, 120))
    if len(faces) == 0:
        return "no face"
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    upper = gray[y:y + int(h * 0.6), x:x + w]
    return "open" if len(EYES.detectMultiScale(upper, 1.1, 4)) else "closed"

def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Camera nahi mila")
    closed_since = None
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        state = eyes_state(frame)
        now = cv2.getTickCount() / cv2.getTickFrequency()
        closed_since = (closed_since or now) if state == "closed" else None
        alert = closed_since is not None and now - closed_since >= LIMIT_SECONDS
        cv2.putText(frame, "WAKE UP!" if alert else state, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255) if alert else (0, 255, 0), 3)
        if alert:
            print("\a", end="", flush=True)
        cv2.imshow("Drowsiness Alert", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
