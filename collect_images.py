import cv2
import os

# عدد الصور اللي عايز تجمعها
NUM_IMAGES = 100  

# ألواح الوجوه – Face Detector جاهز من OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# --- إنشاء الفولدرات لو مش موجودة ---
os.makedirs("dataset/with_mask", exist_ok=True)
os.makedirs("dataset/without_mask", exist_ok=True)

# --- اختيار نوع الصور ---
mode = input("Enter mode (mask / no_mask): ").strip().lower()

if mode == "mask":
    save_path = "dataset/with_mask"
elif mode == "no_mask":
    save_path = "dataset/without_mask"
else:
    print("Wrong choice!")
    exit()

# --- تشغيل الكاميرا ---
cap = cv2.VideoCapture(0)
count = 0

print("Starting… look at the camera!")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تحويل لصورة رمادية
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # اكتشاف الوجه
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # رسم مستطيل على الوجه
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # اقتطاع الوجه وحفظ الصورة
        face_img = frame[y:y+h, x:x+w]
        img_name = f"{save_path}/{mode}_{count}.jpg"
        cv2.imwrite(img_name, face_img)
        count += 1

    cv2.imshow("Collecting Images", frame)

    # إيقاف بالضغط على q أو عند انتهاء العدد
    if cv2.waitKey(1) == ord('q') or count >= NUM_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()

print(f"Done! Saved {count} images to {save_path}")
