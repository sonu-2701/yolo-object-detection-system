import cv2
from ultralytics import YOLO

model=YOLO("yolov8s.pt")

cap=cv2.VideoCapture(0)
if cap is None:
    print("press 'q' to exit")
    exit()
while True:
    ret,frame=cap.read()
    if not ret:
        break
    results=model(frame)
    annotated=results[0].plot()
    print("Detected Objects :",len(results[0].boxes))
    for box in results[0].boxes:
        cls=(int)(box.cls[0])
        conf=(float)(box.conf[0])
        x1,y1,x2,y2=box.xyxy[0]
        print(f"{model.names[cls]}| conf: {conf:.2f}  | Box:{x1:.0f},{y1:0f},{x2:0f},{y2:0f}")
    cv2.imshow("yolo detection",annotated)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()