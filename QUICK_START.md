# 🔥 เริ่มต้นใช้งานระบบออฟไลน์
# [QUICK START] TCS Companion Assistant - Offline Mode

## 📍 3 ขั้นตอนที่ต้องทำ

### ⚡ ขั้นที่ 1: ติดตั้ง (5-10 นาที)

```bash
# ติดตั้ง Python packages
pip install -r requirements-offline.txt

# ติดตั้ง Ollama (ดาวน์โหลดจาก https://ollama.ai)
# (จากเว็บไซต์ ไม่ใช่ pip!)
```

### ⚡ ขั้นที่ 2: ดาวน์โหลดโมเดล (5-10 นาที)

```bash
# เปิดเทอร์มินัลใหม่ (ให้ Ollama ยังคงรัน):
ollama pull scb10x/typhoon2.1-gemma3-4b

# จะแสดงดังนี้:
# pulling manifest
# pulling 9b40a3f54a96...
# [oooooooooooooooooooooo] 100%
```

### ⚡ ขั้นที่ 3: รันระบบ (2-5 นาที)

```bash
# เทอร์มินัลแรก - รัน Ollama:
ollama serve

# เทอร์มินัลสอง - รัน Demo:
python demo.py

# ระบบพร้อมใช้งาน! 🎉
```

---

## ✅ ตรวจสอบการติดตั้ง

```bash
# ทำให้แน่ใจว่า Ollama รัน:
curl http://localhost:11434/api/tags

# ถ้าขึ้น JSON = ✅ OK
# ถ้า "Connection refused" = ❌ ต้องรัน ollama serve
```

---

## ❓ คำถามทั่วไป

### Q: ต้องอินเทอร์เน็ตไหม?
**A:** ❌ ไม่ต้อง! ทั้งหมดรันในเครื่องของคุณ

### Q: ช้ากว่า Google ไหม?
**A:** ✅ ช้ากว่า แต่ใช้ได้ (2-3 วิ ต่อคำตอบ)

### Q: ต้องเตรียม API key ไหม?
**A:** ❌ ไม่ต้อง! เฉพาะโมเดล local

### Q: ยังมีข่าวไหม?
**A:** ❌ ปิดใช้งาน - ต้องมีอินเทอร์เน็ต

### Q: ใช้อะไรเพื่อพูด?
**A:** VachanaTTS (local Thai TTS) ≈ 1-2 วิ

---

## 📱 ตัวอย่างการใช้งาน

```
ผู้ใช้: [พูด] "สวัสดี วันนี้อากาศเป็นไง?"
STT: แปลง → "สวัสดี วันนี้อากาศเป็นไง?"
LLM: คิด (2-3 วิ) → "สวัสดีค่ะ วันนี้ฉันไม่รู้ สภาพอากาศ แต่หวังว่า..."
TTS: พูด (1-2 วิ) → 🔊 "สวัสดีค่ะ..."
```

---

## 🆘 ลืมบ้าง?

### "Connection refused"
```bash
# ต้องรัน Ollama ก่อน:
ollama serve
# ในเทอร์มินัลแยก!
```

### "Model not found"
```bash
# ต้องดาวน์โหลดโมเดล:
ollama pull scb10x/typhoon2.1-gemma3-4b
# รอ 5-10 นาที...
```

### "Out of memory"
```bash
# เครื่องคุณไม่มี RAM พอ
# สลับโมเดล Typhoon หรือโมเดลอื่น ใหญ่ขึ้นหรือเล็กลง:
# ollama pull scb10x/typhoon2.1-gemma3-4b  (4GB)
```

---

## 📖 อ่านเพิ่มเติม

- **OFFLINE_SETUP.md** - แนวทางการติดตั้งโดยละเอียด
- **OFFLINE_CONVERSION_SUMMARY.md** - สรุปการแก้ไข
- **README.md** - เอกสารระบบเดิม

---

## 🎉 เสร็จแล้ว!

ระบบออฟไลน์ของคุณพร้อมแล้ว!

```
✅ STT: faster-whisper (local)
✅ LLM: Ollama Typhoon 2.1 Gemma3 4B (local)
✅ TTS: VachanaTTS (local)
✅ ไม่ต้องอินเทอร์เน็ต
✅ ไม่ต้อง API keys
```

พอพิมพ์ `python demo.py` เพื่อเริ่มต้นใช้!

---

**ติดตั้งเมื่อ:** 2026-05-07  
**เวอร์ชัน:** 1.2 Offline  
**สถานะ:** ✅ Ready
