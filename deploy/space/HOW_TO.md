# เอาแมลงวันขึ้นเว็บ (Hugging Face Spaces)

> ⚠️ **ไม่ฟรีแล้ว (เช็กเมื่อ 25 พ.ย. 2026):** Hugging Face ตอบกลับว่า Space แบบ Docker หรือ Gradio
> ต้องสมัคร PRO (เสียเงิน) ก่อน ถึงจะใช้เครื่อง CPU basic ได้ ที่ยังฟรีอยู่มีแค่ Space แบบ Static
> ซึ่งรันเซิร์ฟเวอร์ของแมลงวันไม่ได้ คู่มือนี้ยังใช้ได้กับคนที่มี PRO และ Dockerfile ใช้กับที่ฝากเว็บ
> แบบ Docker เจ้าอื่นได้เหมือนกัน

เวอร์ชันออนไลน์คุยได้อย่างเดียว ไม่มีหน้า Lab และไม่มีหน้าตั้งค่า (เซิร์ฟเวอร์ไม่มีระบบตั้งค่าอยู่เลย)
คนอื่นแก้ความจำของแมลงวันไม่ได้ และส่งข้อความได้ไม่เกิน 12 ข้อความต่อนาทีรวมทุกคน
ความจำจะกลับเป็นแมลงวันเริ่มต้น (starter) ทุกครั้งที่เซิร์ฟเวอร์รีสตาร์ต

ใช้ RAM ประมาณ 370 MB และตอบแต่ละข้อความใช้เวลา 2–10 วินาทีบนคอมทั่วไป (เครื่องฟรีมี 16 GB)

## 1. ขอคีย์ AI ฟรีจาก Groq (คุณทำเอง)

1. สมัครที่ https://console.groq.com
2. ไปที่ API Keys แล้วกด Create API Key จากนั้นคัดลอกคีย์เก็บไว้ (คีย์จะโชว์แค่ครั้งเดียว)
3. ดูชื่อโมเดลที่ https://console.groq.com/docs/models แล้วเลือกตัวที่รองรับภาษาไทย

ห้ามส่งคีย์ให้ใครหรือวางในแชท เอาไปใส่ในข้อ 2.3 อย่างเดียว

## 2. สร้าง Space (คุณทำเอง)

1. สมัครที่ https://huggingface.co
2. กด New → Space
   - Space name: `talk-with-fruit-fly`
   - License: `cc-by-nc-4.0`
   - SDK: **Docker**, template **Blank**
   - Hardware: **CPU basic (free)**
   - Visibility: Public (หรือเลือก Private ไว้ก่อนเพื่อลองเอง)
3. ใน Space ไปที่ Settings → Variables and secrets
   - **New secret:** `FLYBRAIN_OPENAI_API_KEY` = คีย์ Groq
   - **New variable:** `FLYBRAIN_OPENAI_BASE_URL` = `https://api.groq.com/openai/v1`
   - **New variable:** `FLYBRAIN_OPENAI_MODEL` = ชื่อโมเดลจากข้อ 1.3
4. สร้าง Access Token ที่ https://huggingface.co/settings/tokens แบบ **Write**
   ตอน push ครั้งแรก Windows จะเด้งหน้าต่างให้ล็อกอิน ให้ใส่ชื่อผู้ใช้ Hugging Face และใช้ token นี้แทนรหัสผ่าน

ถ้าไม่ได้ใส่คีย์ แมลงวันก็ยังคุยได้ แต่จะเข้าใจแค่คำสำคัญที่ตั้งไว้

## 3. ส่งโค้ดขึ้น Space

```powershell
git clone https://huggingface.co/spaces/<ชื่อผู้ใช้>/talk-with-fruit-fly build/space
.venv/Scripts/python scripts/build_space.py
cd build/space
git lfs install
git add -A
git commit -m "Talk with a fruit fly"
git push
```

Space จะ build เองประมาณ 3–5 นาที แล้วได้ลิงก์ `https://huggingface.co/spaces/<ชื่อผู้ใช้>/talk-with-fruit-fly`

อัปเดตครั้งต่อไป: รัน `scripts/build_space.py` ใหม่ แล้วทำ `git add`, `commit`, `push` ใน `build/space` อีกรอบ

## ควรรู้

- ถ้าไม่มีใครเข้า 48 ชั่วโมง Space จะหลับ คนแรกที่เข้ามาต้องรอ 1–2 นาทีให้มันตื่น
- โควตาฟรีของ Groq หมดเมื่อไร ข้อความนั้นจะใช้คำสำคัญแทนเอง
- ข้อมูลสมองเป็น CC BY-NC 4.0 ห้ามเอาไปหารายได้ เครดิต FlyWire มีอยู่ในหน้าเว็บแล้ว
- ปิดชั่วคราวได้ที่ Settings → Pause Space
