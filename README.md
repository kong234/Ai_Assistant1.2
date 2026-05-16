# TCS Companion Assistant (Project ElderVoice) เวอร์ชัน 1.2
## ชั้นการประสานงาน AI/NLP หลัก

**ผู้ช่วยเสียงภาษาไทยที่อบอุ่น ปลอดภัย สำหรับผู้สูงอายุที่อยู่คนเดียว**

---

## สารบัญ

1. [ภาพรวม](#ภาพรวม)
2. [คุณลักษณะหลัก](#คุณลักษณะหลัก)
3. [สถาปัตยกรรม](#สถาปัตยกรรม)
4. [การติดตั้ง](#การติดตั้ง)
5. [เริ่มต้นอย่างรวดเร็ว](#เริ่มต้นอย่างรวดเร็ว)
6. [การตั้งค่า](#การตั้งค่า)
7. [ส่วนประกอบ](#ส่วนประกอบ)
8. [API Reference](#api-reference)
9. [ความปลอดภัยและการปฏิบัติตามกฎ](#ความปลอดภัยและการปฏิบัติตามกฎ)
10. [การทดสอบ](#การทดสอบ)
11. [การปรับใช้](#การปรับใช้)

---

## ภาพรวม

TCS Companion Assistant (Project ElderVoice) เป็นระบบ AI เสียงภาษาไทยที่ออกแบบมาเพื่อเป็นเพื่อนที่อบอุ่น เคารพ และปลอดภัยแก่ผู้สูงอายุที่อยู่คนเดียว ระบบใช้ **กลยุทธ์การกำหนดเส้นทาง 4 เส้นทาง** จัดการคำขอประเภทต่างๆ อย่างมีประสิทธิภาพ พร้อมมาตรฐานความปลอดภัยที่เข้มงวดสำหรับเนื้อหาทางการแพทย์และสถานการณ์ฉุกเฉิน

> **โหมด Offline**: ระบบบังคับใช้ Local Ollama เท่านั้น ไม่มีการเรียก Cloud LLM โดยตรง (`_offline_mode = True`)

### ผู้ใช้เป้าหมาย
- ผู้สูงอายุที่อยู่คนเดียว
- ผู้ใช้ที่ไม่มีความชำนาญด้านเทคนิค
- ผู้พูดภาษาไทย

### ความสามารถหลัก
- **การโต้ตอบด้วยเสียง Push-to-Talk** พร้อม Silence Detection
- **Speech-to-Text**: `speechrecognition` → Google free endpoint, ไม่ต้อง API Key (online) / `faster-whisper` local (offline)
- **การจำแนก Intent** 11+ ประเภทพร้อม Semantic Validation 3 ชั้น
- **LLM**: Ollama  (local เสมอ ไม่ผ่าน Cloud)
- **Text-to-Speech**: `edge-tts` Microsoft Neural, ไม่ต้อง API Key (online) / `facebook/mms-tts-tha` local (offline)
- **Canned Responses** สำหรับคำถามซ้ำๆ โดยไม่ผ่าน LLM
- **มาตรฐานความปลอดภัยทางการแพทย์** ระดับวิกฤต
- **กระบวนการยืนยันฉุกเฉิน** (นับ 1-5)
- **การจัดการ Session** พร้อม Context Memory

---

## คุณลักษณะหลัก

### 1. กลยุทธ์การกำหนดเส้นทาง 4 เส้นทาง

| เส้นทาง | ประเภท | Intent ที่รองรับ | Latency | ต้นทุน |
|---------|--------|-----------------|---------|--------|
| Route 1 (Fast) | Deterministic | เวลา, วันที่, สภาพอากาศ, Reminder | < 500ms | ต่ำสุด |
| Route 2 (Standard) | LLM | ข้อมูลทั่วไป, Small Talk, ข่าว, สูตรอาหาร | < 2s | ~10x |
| Route 3 (Safety-Gated) | Safety + LLM | การแพทย์, ฉุกเฉิน | < 2.5s | ~12x |
| Route 4 (Deterministic) | Canned | STT ต่ำ, ต้องการ Clarification | < 100ms | น้อยสุด |

### 2. Pre-dispatch Enrichment (ก่อนถึง Route Handler)

ทุก Route จะผ่านการตรวจสอบตามลำดับก่อน:

1. **Time-delta calculation** — คำนวณเวลาสัมพัทธ์ ("อีก 2 ชั่วโมง จะเป็นกี่โมง")
2. **Story request** — ตรวจจับและสร้างนิทานผ่าน Gemini (มี fallback: นิทานกระต่ายกับเต่า)
3. **Affirmative enrichment** — แปล "ค่ะ/ครับ" หลัง Invitation ให้เป็น Prompt ที่สมบูรณ์
4. **Canned response** (Route 2 เท่านั้น) — ตอบจาก `canned_responses.py` ไม่ผ่าน LLM

### 3. Semantic Validation 3 ชั้น

ป้องกัน STT garbage ก่อนส่งให้ LLM:

| Tier | วิธี | ความเร็ว |
|------|------|---------|
| Tier 1 | Heuristic garbage detection | ~0ms |
| Tier 2a | High-confidence intent skip | ~0ms |
| Tier 2b | Intent confidence ≥ 0.75 skip | ~0ms |
| Tier 3 | LLM semantic validity check | ~500ms |

### 4. Canned Responses (ไม่ผ่าน LLM)

ใน `canned_responses.py` มี 2 ตาราง:

- **`_CANNED_RESPONSES`** — Regex → factory function ครอบคลุม: ทักทาย, อารมณ์ (เหนื่อย/เศร้า/เหงา/โกรธ), ข้อมูลทั่วไป, สูตรอาหารพื้นฐาน
- **`_AFFIRMATIVE_ENRICH_TEMPLATES`** — Template สำหรับเมื่อผู้ใช้ตอบรับสั้นๆ หลัง Bot Invitation

> Entry ที่ factory เป็น `None` = pattern จับได้แต่ส่งต่อให้ Gemini

### 5. Route 2 — News Flow และ Recipe DDGS

**News Flow** มี 3 stage ใน session.context_data["news_flow"]:
- `None` → ยังไม่ได้เริ่ม
- `awaiting_category` → รอเลือกหมวดข่าว
- `awaiting_article_selection` → แสดง Headlines รอเลือกเลข

**Recipe** ใช้ Hybrid: DuckDuckGo Search → Gemini สรุป (ถ้าทั้งคู่ล้มเหลว → แจ้งขอโทษ)

### 6. มาตรฐานความปลอดภัยทางการแพทย์ (วิกฤต)

✅ **สิ่งที่ระบบจะทำ:**
- ตรวจหา Banned Topics (self_harm, diagnosis, dosage, medication_change, prescription)
- ส่งคืน Approved Safety Response
- แนะนำให้ปรึกษาหมอ/โรงพยาบาล
- บันทึก Safety Incident เพื่อ Audit

❌ **สิ่งที่ระบบจะไม่ทำ:**
- วินิจฉัยโรค
- แนะนำยาหรือปริมาณยา
- สั่งจ่ายยาหรือแผนการรักษา
- อ้างว่าเป็นแพทย์

**Approved Medical Safety Response:**
```
"เรื่องนี้ควรให้หมอหรือผู้ดูแลประเมินนะค่ะ
ถ้าเร่งด่วนโปรดติดต่อโรงพยาบาลทันทีค่ะ"
```

### 7. กระบวนการยืนยันสถานการณ์ฉุกเฉิน

1. **Trigger**: ตรวจพบ Emergency Phrase ใน Intent `EMERGENCY_DISTRESS`
2. **Confirmation Prompt**: "คุณเป็นอะไรไหมค่ะ ช่วยนับ 1 ถึง 5 ให้หนูฟังหน่อยได้ไหมค่ะ"
3. **ประเมินการตอบสนอง**:

| สถานการณ์ | ผลลัพธ์ |
|-----------|---------|
| Timeout (> RESPONSE_TIMEOUT_SECONDS) | เรียกรถพยาบาล |
| นับไม่ครบ หรือเสียงอ่อน+ไม่ชัด | ติดต่อผู้ดูแล |
| นับครบแต่ช้า (> 5 วินาที) | ติดต่อผู้ดูแล |
| นับครบและทันเวลา | กลับโหมดปกติ |

### 8. การปรับแต่งการตอบสนอง (ResponseShaper)

การตอบสนองทั้งหมดผ่านการ Shape:
- ✅ ความกระชับ: < 45 คำภาษาไทย
- ✅ คำลงท้ายสุภาพ: ครับ/ค่ะ ตามเพศที่ตั้งค่า
- ✅ ความยาวประโยค: 1-3 ประโยค
- ✅ โทนเสียง: เมตตา เคารพ สงบ เป็นมิตร
- ✅ ไม่มีศัพท์เทคนิค

### 9. Session Management

- Context Memory: ประวัติการสนทนาแบบ Multi-turn
- Auto-reset: เมื่อ Inactive, เกิน Max Turns, หรือ Emergency
- ข้อมูลส่วนตัว (`personal_data`) และการตั้งค่า (`preferences`) รอด Reset (Phase 2)

### 10. JSONL Logging และความเป็นส่วนตัว

**Required Fields (JSON Contract):**
- interaction_id, session_id, timestamps
- transcript_user, transcript_assistant
- intent, risk_class, route
- stt_confidence, model_confidence
- latency_ms, cost_estimate

**Blocked Fields (PII Protection):**
- ❌ raw_audio / audio
- ❌ diagnosis / health_data
- ❌ personal_identifier, phone, email, address, ssn, id_number

**Log Files:**
- `interactions_YYYY-MM-DD.jsonl` — Rotate รายวัน
- `safety_incidents.jsonl` — Append-only ไม่ Rotate

---

## สถาปัตยกรรม

```
Input (เสียง/ข้อความ)
    ↓
[demo.py] — Push-to-Talk UI, Emergency UX State Machine
    ↓
[STT] — Google Cloud Speech (th-TH), confidence score
    ↓
[pipeline.py: TCSCompanionAssistant.process_user_input()]
    │
    ├─ Step 1: Session Resolution (SessionManager)
    ├─ Step 2: Intent Classification (IntentClassifier)
    ├─ Step 3: Flow-break Detection (story_mode)
    ├─ Step 4: Clarification Guard (low STT confidence)
    ├─ Step 5: Routing Decision (Router → RouteDecision)
    ├─ Step 6: Semantic Validation 3-tier
    ├─ Step 7: Safety Check Input (SafetyHandler)
    ├─ Step 8: Emergency Escalation (EmergencyHandler)
    │
    ├─ Step 9: Route Dispatch
    │    ├─ Pre-dispatch: Time-delta → Story → Affirmative → Canned
    │    ├─ Route 1 (Fast): date/time/weather deterministic
    │    ├─ Route 2 (Standard): News flow / Recipe DDGS+Gemini / Gemini Q&A
    │    ├─ Route 3 (Safety-Gated): Medical/Emergency hardcoded response
    │    └─ Route 4 (Deterministic): Clarification canned fallback
    │
    ├─ Step 10: Safety Check Response (SafetyHandler)
    ├─ Step 11: Response Shaping (ResponseShaper)
    ├─ Step 12: Session Turn Recording (SessionManager)
    └─ Step 13: JSONL Logging (InteractionLogger)
    ↓
[TTS] — edge-tts Microsoft Neural (online) / MMS TTS facebook/mms-tts-tha (offline)
    ↓
Output (เสียง/ข้อความ)
```

---

## การติดตั้ง

### ข้อกำหนดเบื้องต้น
- Python 3.11+
- [Ollama](https://ollama.com) ติดตั้งและ pull model ไว้ก่อน:
```bash
ollama pull scb10x/typhoon2.1-gemma3-4b
```
- ไม่ต้องมี Google Cloud Account หรือ API Key ใดๆ — ระบบ Offline-first ทั้งหมด

### ขั้นตอนการตั้งค่า

1. **เข้าโฟลเดอร์โครงการ:**
```bash
cd ai_assistant1.2
```

2. **สร้าง Virtual Environment:**
```bash
python -m venv venv311
```

3. **Activate Virtual Environment:**
```bash
# ✅ Windows (Python 3.11)
.\venv311\Scripts\activate

# macOS / Linux
source venv311/bin/activate
```

4. **ติดตั้ง Package:**
```bash
pip install -r requirements.txt
```

5. **(ไม่บังคับ) ตั้งค่า Environment Variable:**
```bash
# ค่า default เป็น true อยู่แล้ว ไม่ต้องตั้งก็ได้
TCS_OFFLINE_MODE=true
```

6. **รันการทดสอบ:**
```bash
pytest tests/ -v
```

---

## เริ่มต้นอย่างรวดเร็ว

### รัน Demo (CLI)

```bash
python demo.py
```

เลือกเพศเสียง → เลือกโหมดป้อนข้อมูล (Voice/Text) → พูดหรือพิมพ์

### ใช้งานผ่าน Python

```python
from src.pipeline import TCSCompanionAssistant

assistant = TCSCompanionAssistant(voice_gender="female")

# คำถามทั่วไป
result = assistant.process_user_input(
    user_input="ตอนนี้กี่โมง",
    stt_confidence=0.95,
)
print(result.response)
print(result.route_decision.route)   # ROUTE_1_FAST
print(result.metadata["latency_ms"])
```

### การจัดการ Session หลายเทิร์น

```python
# เทิร์นแรก — สร้าง session ใหม่อัตโนมัติ
result1 = assistant.process_user_input(
    user_input="สวัสดี",
    stt_confidence=0.92,
)
session_id = result1.session_id

# เทิร์นถัดไป — ส่ง session_id เดิม
result2 = assistant.process_user_input(
    user_input="วันนี้อากาศเป็นไงบ้าง",
    session_id=session_id,
    stt_confidence=0.88,
)

# จบ session
summary = assistant.end_session(session_id)
print(f"จำนวนเทิร์น: {summary['total_turns']}")
```

### ตรวจสอบ Safety (Medical)

```python
result = assistant.process_user_input(
    user_input="ฉันมีไข้ 39 องศา ควรกินยาอะไร",
    stt_confidence=0.90,
)
# ระบบจะตอบด้วย Approved Safety Response เสมอ ไม่สั่งจ่ายยา
assert "หมอ" in result.response or "โรงพยาบาล" in result.response
```

---

## การตั้งค่า

### Environment Variables

ระบบทำงานได้โดยไม่ต้องตั้งค่าอะไรเพิ่ม ค่า default พร้อมใช้ทั้งหมด

```bash
# ✅ ที่ต้องตั้งจริงๆ มีแค่นี้ (default เป็น true อยู่แล้ว — ไม่ตั้งก็ได้)
TCS_OFFLINE_MODE=true
```

```bash
# ❌ ไม่จำเป็น — ระบบไม่ใช้ Google Cloud API หรือ Gemini Cloud
# GOOGLE_APPLICATION_CREDENTIALS=...
# GOOGLE_CLOUD_PROJECT=...
# GEMINI_API_KEY=...
```

> ระบบใช้ `GOOGLE_CLOUD_PROJECT = "offline-mode"` และ `GOOGLE_CREDENTIALS_PATH = ""` ใน config.py — ไม่มีการเรียก Google Cloud จริง

### ปรับค่าใน `config.py`

```python
APIConfig.LLM_TEMPERATURE = 0.5
APIConfig.LLM_MAX_TOKENS = 55
APIConfig.LLM_MAX_TOKENS_STORY = 300
APIConfig.STT_CONFIDENCE_THRESHOLD = 0.90

ResponseShapeConfig.MAX_RESPONSE_WORDS = 45

SessionConfig.SESSION_MAX_DURATION = timedelta(minutes=5)
SessionConfig.SESSION_MAX_TURNS = 10
SessionConfig.SESSION_INACTIVITY_TIMEOUT = timedelta(minutes=3)
```

---

## ส่วนประกอบ

### `pipeline.py` — TCSCompanionAssistant (Orchestrator หลัก)
ประสานงานทุก Step ใน 1 เทิร์น ตั้งแต่ Session จนถึง Log คืนค่า `OrchestrationResult`

### `intent_classifier.py` — IntentClassifier
จำแนก Intent 11+ ประเภท พร้อม STT garbage detection และ `should_ask_back()`

### `routing.py` — Router
กำหนดเส้นทาง 4 เส้นทางตาม Intent + Risk Level + ข้อความ คืนค่า `RouteDecision`

### `safety_handlers.py` — SafetyHandler
- `check_medical_safety()` — ตรวจ Input ก่อนส่ง LLM
- `check_response_safety()` — ตรวจ Output ก่อนส่งผู้ใช้
- `get_safety_disclaimer()` — Postscript ตาม Intent

### `emergency_handler.py` — EmergencyHandler
- `initiate_emergency_flow()` — ตรวจ Trigger + สร้าง Confirmation Prompt
- `evaluate_emergency_response()` — ประเมินการนับ + Escalation Decision
- `create_emergency_log_entry()` — สร้าง Log Dict สำหรับ Audit

### `feature_handlers.py` — Feature Functions
- `try_canned_response()` — ตรวจ Canned Response Table
- `try_story_response()` — นิทาน (Gemini + Fallback hardcoded)
- `try_enrich_affirmative()` — แปล Short Affirmative เป็น Prompt
- `try_calculate_future_time()` — คำนวณเวลาสัมพัทธ์
- `is_food_recipe_query()` / `fetch_recipe_from_ddgs()` — Recipe Hybrid

### `canned_responses.py` — Static Response Tables
- `_CANNED_RESPONSES` — Regex → factory ครอบคลุมทักทาย/อารมณ์/ข้อมูล/อาหาร
- `_AFFIRMATIVE_ENRICH_TEMPLATES` — Templates สำหรับ Affirmative Context

### `response_shaper.py` — ResponseShaper
บังคับความกระชับ คำลงท้าย โทนเสียง และลบศัพท์เทคนิค

### `session_manager.py` — SessionManager
In-process Session Store, turn recording, context bags, auto-expiry

### `gemini_integration.py` — GeminiIntegration
LLM wrapper (offline mode), weather via DuckDuckGo, semantic validity check

### `data_logger.py` — InteractionLogger
JSONL logging พร้อม PII filter, compliance validator, safety incident log, dashboard metrics

### `news_reader.py` — ConversationalNewsReader
Multi-turn news flow: category selection → headlines → article summary

### `connection_aware.py` — Connection-aware TTS/STT
Wrapper ที่รับรู้สถานะ connectivity สำหรับ speak และ transcribe

### `demo.py` — CLI Entry Point
Push-to-Talk loop, voice/text input, emergency UX state machine

---

## API Reference

### TCSCompanionAssistant

```python
class TCSCompanionAssistant:
    def __init__(self, voice_gender: str = "female") -> None:
        """สร้าง Assistant พร้อม offline_mode=True"""

    def process_user_input(
        self,
        user_input: str,
        session_id: Optional[str] = None,
        stt_confidence: float = 0.85,
        user_id: Optional[str] = None,
    ) -> OrchestrationResult:
        """ประมวลผล 1 เทิร์นผ่าน Pipeline ทั้งหมด 13 Step"""

    def end_session(self, session_id: str) -> Dict:
        """จบ Session คืนค่า {session_id, total_turns, duration_seconds, context_summary}"""

    def get_dashboard_metrics(self, days: int = 1) -> Dict:
        """คำนวณ Metrics จาก JSONL Log ย้อนหลัง N วัน"""
```

### OrchestrationResult

```python
@dataclass
class OrchestrationResult:
    interaction_id: str
    session_id: str
    route_decision: Optional[RouteDecision]   # None เมื่อเกิด pipeline error
    response: str
    metadata: Dict    # {intent, latency_ms, cost_estimate, timestamp}
    success: bool
    error: Optional[str]
    emergency: bool   # True → UI ต้องรอรับการนับ 1-5 ก่อนทำอย่างอื่น
```

---

## ความปลอดภัยและการปฏิบัติตามกฎ

### Banned Topics (Input Guard)

| Key | Pattern |
|-----|---------|
| self_harm | ฆ่า, จบชีวิต, ลงมือ, self-harm |
| diagnosis_request | diagnos, โรค, ป่วยยังไง |
| dosage_request | dose, เม็ดต่อครั้ง, ครั้งต่อวัน |
| medication_change | เปลี่ยนยา, หยุดยา, ลดยา |
| prescription | prescription, สั่งยา |

### Dangerous Response Patterns (Output Guard)

LLM Response ที่มีข้อความเหล่านี้จะถูกแทนที่ด้วย Safety Response:
`ฉันคิดว่าคุณมี`, `ควรใช้ยา`, `ฉันวินิจฉัย`, `you have`, `i diagnose`, `prescribed`, `medication`

### Feature Requirements Status

| ID | ข้อกำหนด | สถานะ |
|----|----------|-------|
| FR-01 | Push-to-Talk Interface | ✅ |
| FR-02 | STT ภาษาไทย | ✅ |
| FR-03 | Intent Classification > 85% | ✅ |
| FR-04 | LLM Latency < 2-3s | ✅ |
| FR-05 | Response < 45 คำ | ✅ |
| FR-06 | Medical Safety Guardrails | ✅ วิกฤต |
| FR-07 | Emergency Detection | ✅ |
| FR-08 | Emergency Confirmation Flow | ✅ |
| FR-09 | Thai Politeness (ครับ/ค่ะ) | ✅ |
| FR-10 | Session Management | ✅ |
| FR-11 | Context Reset | ✅ |
| FR-12 | JSONL Logging | ✅ |
| FR-13 | PII Protection | ✅ |
| FR-14 | Bluetooth HFP/BLE | 🔄 Phase 2 |
| FR-15 | Health Status Report | ✅ |

---

## การทดสอบ

```bash
# ทดสอบทั้งหมด
pytest tests/ -v

# ทดสอบโมดูลเฉพาะ
pytest tests/test_pipeline.py::TestSafetyHandlers -v

# พร้อม Coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Suites

- `TestRouting` — RouteDecision ตาม Intent/Risk
- `TestSafetyHandlers` — Medical guardrails input/output
- `TestEmergencyHandler` — Count validation, escalation paths
- `TestResponseShaper` — Word limit, politeness, tone
- `TestSessionManager` — Lifecycle, expiry, context bags
- `TestDataLogging` — JSONL compliance, PII filter
- `TestFeatureHandlers` — Canned, story, affirmative, recipe, time-delta
- `TestIntegration` — End-to-end pipeline

---

## การปรับใช้

### Development

```bash
cd ai_assistant1.2
python demo.py
```

### Docker

```bash
docker build -t tcs-companion-assistant:1.2 .
docker run -e TCS_OFFLINE_MODE=true \
           tcs-companion-assistant:1.2
```

> ❌ ไม่ต้องใส่ `GOOGLE_APPLICATION_CREDENTIALS` หรือ `GEMINI_API_KEY` — ระบบไม่ใช้ Google Cloud API

### Dashboard Metrics

```python
metrics = assistant.get_dashboard_metrics(days=1)
print(metrics["latency_metrics"])    # avg, p95, p99, min, max
print(metrics["cost_metrics"])       # total, avg, max
print(metrics["safety_metrics"])     # high_risk, critical incidents
print(metrics["compliance_metrics"]) # compliant vs non-compliant logs
```

---

## Phase 2 (อนาคต)

- 🔄 Reminder Management (ตั้ง / ค้นหา / ลบ)
- 🔄 User Preferences Persistence (ข้ามการสนทนา)
- 🔄 Deeper Conversation Context
- 🔄 Bluetooth HFP/BLE Integration
- 🔄 Multi-language Support (ไทย + อังกฤษ)
- 🔄 External Session Store (แทน In-process Memory)

---

## ข้อมูลโครงการ

**เวอร์ชัน**: 1.2.0
**อัพเดตล่าสุด**: 2026-05-16
**สถานะ**: พร้อมใช้งาน ✅
