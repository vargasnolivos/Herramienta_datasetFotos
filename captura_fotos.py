import cv2
import os
import time

dataset_path = "dataset"
os.makedirs(dataset_path, exist_ok=True)

def capture_photos(person_name, num_photos=50, delay=2):
    person_name = person_name.replace(" ", "_")
    person_path = os.path.join(dataset_path, person_name)
    os.makedirs(person_path, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    cap = cv2.VideoCapture(0)

    print(f"\n📸 Captura automática iniciada ({num_photos} fotos)")
    print(f"👉 Tienes {delay} segundos para cambiar de posición entre cada foto\n")

    count = 0
    last_capture_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error con la cámara")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        current_time = time.time()
        remaining_time = delay - (current_time - last_capture_time)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (200, 200))

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            # Captura automática cada "delay" segundos
            if (current_time - last_capture_time) >= delay and count < num_photos:
                img_name = f"{person_name}_{count+1}.jpg"
                cv2.imwrite(os.path.join(person_path, img_name), roi_gray)

                count += 1
                last_capture_time = current_time

                print(f"Foto {count}/{num_photos} capturada")

        # Mostrar contador y tiempo restante
        cv2.putText(frame, f"{count}/{num_photos}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        if count < num_photos:
            cv2.putText(frame, f"Siguiente foto en: {max(0,int(remaining_time))}s", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        else:
            cv2.putText(frame, "Captura completa", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        cv2.imshow("Captura de Fotos", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        if count >= num_photos:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Se capturaron {count} fotos de {person_name}")


if __name__ == "__main__":
    person_name = input("Ingrese el nombre o ID: ").strip()
    capture_photos(person_name, delay=1)