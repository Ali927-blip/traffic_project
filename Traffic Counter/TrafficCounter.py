import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import *
from multiprocessing import Process  # استيراد مكتبة تعدد العمليات (Multiprocessing)

# 1. إعدادات النموذج والثوابت (خارج الدالة)
# نستخدم نموذج NANO لتسريع المعالجة (مهم للمعالجة المتوازية)
MODEL_PATH = "../Yolo-Weights/yolov8L.pt"
MODEL = YOLO(MODEL_PATH)

# فئات المركبات المسموح بها
ALLOWED_CLASSES = ["car", "truck", "bus", "motorbike", "bicycle"]

# قائمة أسماء الفئات الكاملة
CLASS_NAMES = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
               "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
               "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
               "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
               "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
               "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
               "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
               "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
               "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
               "teddy bear", "hair drier", "toothbrush"
               ]


# دالة معالجة الفيديو الرئيسية (تمثل منطق الكود السابق)
def process_video(video_path, window_title, output_filename):
    """
    تقوم هذه الدالة بمعالجة ملف فيديو واحد وتتبع المركبات وعرض النتيجة.
    """

    # تحميل الفيديو وتتبع SORT
    cap = cv2.VideoCapture(video_path)
    tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    # قائمة totalCount غير مستخدمة للعد التراكمي، لكن سنبقيها فارغة
    # لضمان عدم حدوث عد تراكمي غير مرغوب فيه في هذه الدالة.
    totalCount = []

    resize_width, resize_height = 640, 480

    while True:
        success, img = cap.read()
        if not success:
            print(f"[{window_title}] انتهى الفيديو.")
            break

        # إذا كان الأداء بطيئاً جداً، قم بتفعيل هذا السطر
        img = cv2.resize(img, (resize_width, resize_height))

        # 2. الكشف (Detection)
        results = MODEL(img, stream=True)
        detections = np.empty((0, 5))

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1

                conf = math.ceil((box.conf[0] * 100)) / 100
                cls = int(box.cls[0])
                currentClass = CLASS_NAMES[cls]

                # تصفية المركبات فقط بثقة عالية
                if currentClass in ALLOWED_CLASSES and conf > 0.3:
                    currentArray = np.array([x1, y1, x2, y2, conf])
                    detections = np.vstack((detections, currentArray))

        # 3. التتبع (Tracking)
        resultsTracker = tracker.update(detections)

        # 4. العد والعرض (Real-Time Count)
        vehicle_count = len(resultsTracker)  # العد في الوقت الفعلي

        for result in resultsTracker:
            x1, y1, x2, y2, id = result
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            # رسم مستطيل التتبع ومعرف المركبة
            cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
            cvzone.putTextRect(img, f'vid: {int(id)}', (max(0, x1), max(35, y1)),
                               scale=1.5, thickness=2, colorT=(0, 0, 0), colorR=(240, 255, 255), offset=5)

        # عرض عدد المركبات الحالي
        cvzone.putTextRect(img, f'Count: {vehicle_count}', (25, 50), scale=2, thickness=2, colorT=(75, 0, 130),
                           colorR=(230, 230, 250), font=cv2.FONT_HERSHEY_PLAIN, offset=10, border=2, colorB=(0, 0, 0))

        # حفظ العدد في ملف الإخراج المنفصل
        with open(output_filename, "w") as f:
            f.write(f"Real-Time Traffic Count for {window_title}: {vehicle_count}")

        # عرض الفيديو
        cv2.imshow(window_title, img)

        # الانتظار لمدة 1 مللي ثانية والتحقق من زر الإغلاق
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# الدالة الرئيسية لتشغيل العمليات المتوازية
if __name__ == '__main__':

    # قائمة الفيديوهات التي تريد معالجتها
    videos_to_process = [
        {"path": "../Videos/trafficsmall.mp4", "title": "Video 1 (trafficsmall)", "output": "count_video1.txt"},
        {"path": "../Videos/Traffic1.mp4", "title": "Video 2 (Traffic1)", "output": "count_video2.txt"},
        {"path": "../Videos/cars.mp4", "title": "Video 3 (Cars)", "output": "count_video3.txt"},
        {"path": "../Videos/trafficsample.mp4", "title": "Video 4 (trafficsample)", "output": "count_video4.txt"},
    ]

    processes = []

    # إنشاء وتجهيز العمليات (Processes)
    for video in videos_to_process:
        # إنشاء عملية جديدة
        p = Process(target=process_video, args=(video["path"], video["title"], video["output"]))
        processes.append(p)

    # بدء العمليات
    for p in processes:
        p.start()

    # انتظار انتهاء جميع العمليات
    for p in processes:
        p.join()

    print("انتهت معالجة جميع الفيديوهات.")