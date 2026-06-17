import cv2
import numpy as np
from ultralytics import YOLO
import time

def renk_analizi_yap(lamba_kesiti):
    if lamba_kesiti.size == 0:
        return "Bilinmiyor"
    
    hsv = cv2.cvtColor(lamba_kesiti, cv2.COLOR_BGR2HSV)
    
    # Kırmızı maskesi
    alt_kirmizi1 = np.array([0, 100, 100])
    ust_kirmizi1 = np.array([10, 255, 255])
    alt_kirmizi2 = np.array([160, 100, 100])
    ust_kirmizi2 = np.array([180, 255, 255])
    mask_kirmizi = cv2.inRange(hsv, alt_kirmizi1, ust_kirmizi1) + cv2.inRange(hsv, alt_kirmizi2, ust_kirmizi2)
    
    # Sarı maskesi
    alt_sari = np.array([15, 100, 100])
    ust_sari = np.array([35, 255, 255])
    mask_sari = cv2.inRange(hsv, alt_sari, ust_sari)
    
    # Yeşil maskesi
    alt_yesil = np.array([40, 50, 50])
    ust_yesil = np.array([90, 255, 255])
    mask_yesil = cv2.inRange(hsv, alt_yesil, ust_yesil)
    
    kirmizi_piksel = cv2.countNonZero(mask_kirmizi)
    sari_piksel = cv2.countNonZero(mask_sari)
    yesil_piksel = cv2.countNonZero(mask_yesil)
    
    esik = 15
    kirmizi_var = kirmizi_piksel > esik
    sari_var = sari_piksel > esik
    yesil_var = yesil_piksel > esik
    
    if kirmizi_var and sari_var: return "KIRMIZI_SARI"
    elif yesil_var and sari_var: return "YESIL_SARI"
    elif sari_var and not kirmizi_var and not yesil_var: return "SADECE_SARI"
    elif yesil_var: return "DUZ_YESIL"
    elif kirmizi_var: return "DUZ_KIRMIZI"
    return "BELIRSIZ"

def main():
    print("🧠 Chayble.AI - Vaccino Otonom Sürüs Beyni Bellege Aliniyor...")
    model = YOLO("yolov8n.pt") 
    
    denenecek_indeksler = [2, 3, 1, 0]
    cap = None
    secilen_idx = -1
    
    print("🔍 DroidCam telefon baglantisi taraniyor...")
    for idx in denenecek_indeksler:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        time.sleep(0.3)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                secilen_idx = idx
                break
            cap.release()
            cap = None

    if cap is None:
        print("❌ HATA: Telefon kamerasina (DroidCam) baglanilamadi!")
        print("💡 Lütfen telefonda ve bilgisayarda DroidCam Client'in acik oldugundan emin ol Patron.")
        return

    # Kamera çözünürlük sabitleme
    genislik = 640
    yukseklik = 480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    ekran_merkezi = genislik // 2

    print(f"\n📲 TELEFON BAĞLANTISI BAŞARILI! (Kanal: {secilen_idx})")
    print("🚀 VACCINO AKTİF! Kapatmak icin harici ekrandayken ESC tusuna bas.\n")
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        results = model(frame, stream=True, device="cpu")
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # --- TRAFİK LAMBASI MANTIĞI (ID: 9) ---
                if cls_id == 9:
                    h, w, _ = frame.shape
                    lamba_kesiti = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                    durum = renk_analizi_yap(lamba_kesiti)
                    
                    metin, renk = "Trafik Lambasi", (255, 255, 255)
                    if durum == "KIRMIZI_SARI": metin, renk = "Gecmeye Hazirlan!", (0, 165, 255)
                    elif durum == "YESIL_SARI": metin, renk = "Durmaya Hazirlan!", (0, 255, 255)
                    elif durum == "SADECE_SARI": metin, renk = "bune aq", (0, 255, 255)
                    elif durum == "DUZ_YESIL": metin, renk = "Gec", (0, 255, 0)
                    elif durum == "DUZ_KIRMIZI": metin, renk = "Dur", (0, 0, 255)
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 3)
                    cv2.putText(frame, f"[TRAFIK] {metin}", (x1, max(y1 - 10, 20)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)

                # --- YAYA / İNSAN KAÇIŞ MANTIĞI (ID: 0) ---
                elif cls_id == 0:
                    yaya_merkez_x = (x1 + x2) // 2
                    
                    if abs(yaya_merkez_x - ekran_merkezi) < 50:
                        yon_mesaji = "ACIL DUR! Onunde Insan Var!"
                        kutu_renk = (0, 0, 255)
                    elif yaya_merkez_x < ekran_merkezi:
                        yon_mesaji = "Yaya Solda -> SAGA DON"
                        kutu_renk = (255, 0, 255)
                    else:
                        yon_mesaji = "Yaya Sagda <- SOLA DON"
                        kutu_renk = (255, 255, 0)
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), kutu_renk, 3)
                    cv2.putText(frame, f"[ROTASYON] {yon_mesaji}", (x1, max(y1 - 10, 20)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, kutu_renk, 2)
                    cv2.line(frame, (ekran_merkezi, yukseklik), (yaya_merkez_x, y2), kutu_renk, 2)

        # Merkez rota çizgisi
        cv2.line(frame, (ekran_merkezi, 0), (ekran_merkezi, yukseklik), (120, 120, 120), 1, cv2.LINE_AA)

        cv2.imshow("Chayble.AI - Vaccino Otonom Projesi", frame)

        if cv2.waitKey(1) & 0xFF == 27: # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
