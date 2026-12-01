"use strict";

// Interface language (English / Thai) for every page. Loaded first.
// t("English text", {vars}) returns the Thai text when Thai is on, else the English; unknown text
// (e.g. neuron names, model notes) stays as it is. Static markup is marked with data-i18n (text),
// data-i18n-html (key -> trusted markup from this file only) and data-i18n-attr ("placeholder,title").
// The choice is remembered per browser; switching reloads the page.

const LANG = (() => {
  try {
    return localStorage.getItem("fly-lang") === "th" ? "th" : "en";
  } catch (e) {
    return "en";
  }
})();
document.documentElement.lang = LANG;

const TH = {
  // ---------- shared ----------
  "Talk with a fruit fly": "คุยกับแมลงวันผลไม้",
  Chat: "แชต",
  Lab: "แล็บ",
  Settings: "การตั้งค่า",
  "Model of anatomical connectivity, not a recording of a living fly.":
    "เป็นแบบจำลองจากโครงข่ายเซลล์ประสาท ไม่ใช่การบันทึกจากแมลงวันที่มีชีวิต",
  "foot-data":
    'ข้อมูลคอนเนกโทม: <a href="https://flywire.ai" rel="noopener">FlyWire</a> (Dorkenwald et al. 2024; Schlegel et al. 2024) สัญญาอนุญาต <a href="https://creativecommons.org/licenses/by-nc/4.0/" rel="noopener license">CC BY-NC 4.0</a> แบบจำลองสมองตาม Shiu et al. 2024',
  "foot-data-lab":
    'ข้อมูลคอนเนกโทม: <a href="https://flywire.ai" rel="noopener">FlyWire</a> (Dorkenwald et al. 2024; Schlegel et al. 2024) สัญญาอนุญาต <a href="https://creativecommons.org/licenses/by-nc/4.0/" rel="noopener license">CC BY-NC 4.0</a>',
  low: "น้อย",
  med: "กลาง",
  high: "มาก",
  "could not reach the server": "ติดต่อเซิร์ฟเวอร์ไม่ได้",
  "Could not reach the server.": "ติดต่อเซิร์ฟเวอร์ไม่ได้",
  "server error (HTTP {s})": "เซิร์ฟเวอร์ผิดพลาด (HTTP {s})",

  // ---------- senses, feelings, behaviors (labels sent by the server) ----------
  "Sugar taste": "รสหวาน",
  "Water taste": "รสน้ำ",
  "Bitter taste": "รสขม",
  "Antenna touch / wind": "แตะหนวด / ลม",
  "Looming shadow": "เงาพุ่งเข้าหา",
  "Hearing (your voice)": "ได้ยิน (เสียงคุณ)",
  sugar: "น้ำตาล",
  water: "น้ำ",
  bitter: "ขม",
  antenna_touch: "แตะหนวด",
  looming: "เงาพุ่งเข้าหา",
  hearing: "การได้ยิน",
  "Sweet craving": "อยากของหวาน",
  Thirst: "กระหายน้ำ",
  Disgust: "ขยะแขยง",
  Fear: "กลัว",
  Touch: "สัมผัส",
  "Hearing your voice": "ได้ยินเสียงคุณ",
  Good: "ดี",
  Bad: "ไม่ดี",
  Hunger: "หิว",
  Happy: "ความสุข",
  Sad: "เศร้า",
  "Feeding (proboscis extension)": "กินอาหาร (ยื่นงวง)",
  "Antennal grooming": "ทำความสะอาดหนวด",
  "Escape takeoff": "บินหนี",
  "shortcut: stimulates visual projection neurons directly, not the eye":
    "ทางลัด: กระตุ้นเซลล์ประสาทส่งภาพโดยตรง ไม่ผ่านตา",
  "shortcut: a typed message stands for sound at the antennae; the model has no ears for words":
    "ทางลัด: ข้อความที่พิมพ์แทนเสียงที่หนวด แบบจำลองไม่มีหูฟังคำพูด",
  "no sensory channel for this": "ไม่มีประสาทสัมผัสที่ตรงกับข้อความนี้",
  "no sensory channel": "ไม่มีประสาทสัมผัสที่ตรงกัน",

  // starter sentences (Thai versions still hit the keyword lists)
  "Here's a drop of sugar water": "นี่น้ำตาลหยดหนึ่งนะ",
  "Have a sip of plain water": "ดื่มน้ำเปล่าสักหน่อยสิ",
  "This tastes bitter and nasty": "อันนี้รสขมอี๋",
  "I'm blowing on your antennae": "กำลังเป่าลมใส่หนวดนะ",
  "A big shadow is coming at you!": "ระวัง! มีเงาใหญ่พุ่งมา",
  "Hello little fly, can you hear me?": "สวัสดีแมลงวันตัวน้อย ได้ยินไหม",

  // ---------- chat page ----------
  "Say something, then watch a simulated fly brain decide what to do.":
    "ลองพูดอะไรสักอย่าง แล้วดูว่าสมองแมลงวันจำลองตัดสินใจว่าจะทำอะไร",
  "how-1": "<b>คุณพูดอะไรสักอย่าง</b>กับแมลงวัน",
  "how-2": "<b>ถูกแปลงเป็นประสาทสัมผัส</b>: รส สัมผัส เสียง หรือเงา",
  "how-3":
    "<b>สมองตอบสนอง</b>: เซลล์ประสาทแมลงวันจริง 138,584 ตัวเลือกว่าจะทำอะไร",
  "How it works": "ทำงานอย่างไร",
  "Or give it a sense directly:": "หรือส่งประสาทสัมผัสโดยตรง:",
  "Say something to the fly, e.g. here's some sugar water":
    "พูดอะไรกับแมลงวันก็ได้ เช่น นี่น้ำหวานนะ",
  "Message to the fly": "ข้อความถึงแมลงวัน",
  Send: "ส่ง",
  "Specimen · D. melanogaster": "ตัวอย่าง · D. melanogaster",
  Simulated: "จำลองแล้ว",
  "Simulating…": "กำลังจำลอง…",
  "Waiting for you": "รอคุณอยู่",
  "No result": "ไม่มีผล",
  "Nothing sent": "ไม่ได้ส่งอะไร",
  "Nothing sensed": "ไม่ได้รับรู้อะไร",
  "translating…": "กำลังแปล…",
  "simulating 138,584 neurons…": "กำลังจำลองเซลล์ประสาท 138,584 ตัว…",
  "Say hi to the fly": "ทักทายแมลงวัน",
  "Tap a message to start, or type your own below.":
    "แตะข้อความเพื่อเริ่ม หรือพิมพ์เองด้านล่าง",
  "Teach it a word in the Lab →": "สอนคำให้มันในแล็บ →",
  "It wants to eat.": "มันอยากกิน",
  "It's a little curious about eating.": "มันเริ่มสนใจอยากกินนิดๆ",
  "Its proboscis twitches a little.": "งวงของมันขยับนิดหน่อย",
  "It might want a taste.": "มันอาจอยากลองชิมดู",
  "It reaches out its proboscis to eat.": "มันยื่นงวงออกมาจะกิน",
  "It looks hungry.": "ดูท่ามันจะหิว",
  "It really wants to eat!": "มันอยากกินมากๆ!",
  "Its proboscis shoots right out!": "งวงยื่นออกมาเต็มที่เลย!",
  "It's starving for that!": "มันหิวสุดๆ!",
  "It reaches to eat, then stops: too bitter.":
    "มันจะยื่นงวงกิน แต่หยุดเพราะขมเกินไป",
  "Hungry, but the bitterness puts it off.": "หิวนะ แต่รสขมทำให้มันไม่อยากกิน",
  "It gives its antennae a quick wipe.": "มันเช็ดหนวดเบาๆ ทีนึง",
  "It touches its antennae.": "มันแตะหนวดตัวเอง",
  "It rubs its antennae clean.": "มันถูหนวดให้สะอาด",
  "It grooms its antennae with its front legs.": "มันใช้ขาหน้าเช็ดหนวด",
  "It scrubs its antennae hard!": "มันขัดหนวดอย่างแรง!",
  "It can't stop cleaning its antennae!": "มันเช็ดหนวดไม่หยุดเลย!",
  "It gets a little jumpy.": "มันเริ่มระแวงนิดๆ",
  "It tenses up, ready to go.": "มันเกร็งตัว พร้อมจะไป",
  "It's about to take off!": "มันกำลังจะบินขึ้น!",
  "It wants to get away.": "มันอยากหนีไปให้ไกล",
  "It jumps to fly away right now!": "มันกระโดดพร้อมบินหนีทันที!",
  "Full panic: it takes off!": "ตกใจสุดขีด มันพุ่งตัวบินหนี!",
  "It doesn't like that taste, but it doesn't move.":
    "มันไม่ชอบรสนี้ แต่ไม่ได้ขยับ",
  "It heard your voice and stayed still.": "มันได้ยินเสียงคุณ แต่อยู่นิ่งๆ",
  "Its antennae picked up your voice, but nothing more.":
    "หนวดของมันรับเสียงคุณได้ แต่ไม่มีอะไรเกิดขึ้นต่อ",
  "It just stays still.": "มันอยู่นิ่งๆ",
  " and ": "และ",
  "It's getting used to {s}: you sent it {n} times in the last 2 minutes, so it feels weaker.":
    "มันเริ่มชินกับ{s}แล้ว: คุณส่งมา {n} ครั้งใน 2 นาที เลยรู้สึกเบาลง",
  "Backing away (moonwalker)": "ถอยหลังหนี (moonwalker)",
  "It starts to lean back.": "มันเริ่มเอนตัวถอยหลัง",
  "It shifts its weight backward a little.": "มันขยับตัวถอยหลังนิดหน่อย",
  "It backs away.": "มันถอยหลังหนี",
  "It walks backward, away from it.": "มันเดินถอยหลังออกห่าง",
  "It backs away fast!": "มันรีบถอยหลังหนี!",
  "It scrambles backward!": "มันถอยหลังกระเจิง!",
  "It wants to eat, but the bitter taste holds it back.":
    "มันอยากกิน แต่รสขมทำให้มันชะงัก",
  "It cleans its antennae.": "มันทำความสะอาดหนวด",
  "It gets ready to fly away.": "มันเตรียมบินหนี",
  "{b} switched on.": "{b} ทำงาน",
  "{b} was held back.": "{b} ถูกยับยั้ง",
  "The fly heard you, but didn't move.": "แมลงวันได้ยินคุณ แต่ไม่ขยับ",
  "No visible reaction.": "ไม่มีปฏิกิริยาที่มองเห็น",
  "It doesn't like that: bitter holds back eating, but there's no movement to see.":
    "มันไม่ชอบ: รสขมยับยั้งการกิน แต่ไม่มีการขยับให้เห็น",
  "Remembers '{w}' → {v} (PI {pi}) — Lab memory-centre model":
    "จำคำว่า '{w}' ได้ → {v} (PI {pi}) — แบบจำลองศูนย์ความจำในแล็บ",
  "translated by {src}": "แปลโดย {src}",
  "You sent a sense directly": "คุณส่งประสาทสัมผัสโดยตรง",
  "Feelings in your words": "ความรู้สึกในคำพูดของคุณ",
  "the fly can't feel this yet": "แมลงวันยังรู้สึกสิ่งนี้ไม่ได้",
  "not sent (under {n}%)": "ไม่ได้ส่ง (ต่ำกว่า {n}%)",
  "Teach the fly:": "สอนแมลงวัน:",
  "{w} = {k} · {n} pairing": "{w} = {k} · จับคู่ {n} ครั้ง",
  "{w} = {k} · {n} pairings": "{w} = {k} · จับคู่ {n} ครั้ง",
  "or pick another word:": "หรือเลือกคำอื่น:",
  "pick a word:": "เลือกคำ:",
  "Teach {w} = {k}": "สอนว่า {w} = {k}",
  "Teaching… (saves to the fly's memory)":
    "กำลังสอน… (บันทึกลงความจำของแมลงวัน)",
  "Waiting for the Lab…": "รอแล็บอยู่…",
  "The Lab isn't available right now.": "ตอนนี้แล็บใช้งานไม่ได้",
  "Lost track of the teaching job.": "ติดตามงานสอนไม่ได้",
  "Teaching failed.": "สอนไม่สำเร็จ",
  "Teaching didn't finish; nothing was saved.": "สอนไม่เสร็จ ไม่ได้บันทึกอะไร",
  "The Lab refused that word.": "แล็บไม่รับคำนี้",
  approaches: "เข้าหา",
  avoids: "หลีกเลี่ยง",
  ignores: "ไม่สนใจ",
  "The fly learned: {v} '{w}' (PI {pi}) · saved to its memory · ":
    "แมลงวันเรียนรู้แล้ว: {v} '{w}' (PI {pi}) · บันทึกลงความจำแล้ว · ",
  "See it in the Lab": "ดูในแล็บ",
  active: "ทำงาน",
  suppressed: "ถูกยับยั้ง",
  Details: "รายละเอียด",
  "Behavior readouts": "ค่าที่อ่านได้ของพฤติกรรม",
  "Top {n} neurons by change": "เซลล์ประสาท {n} ตัวที่เปลี่ยนมากที่สุด",
  "Cell type": "ชนิดเซลล์",
  "Root ID": "Root ID",
  "Rate (Hz)": "อัตรา (Hz)",
  "Δ vs baseline": "Δ เทียบค่าพื้นฐาน",
  Simulation: "การจำลอง",
  Citations: "อ้างอิง",
  Notes: "หมายเหตุ",
  "Something went wrong: {r}": "เกิดข้อผิดพลาด: {r}",
  "The channel chips below the thread still work: they stimulate the brain directly, without the AI translator.":
    "ปุ่มประสาทสัมผัสด้านล่างยังใช้ได้ ปุ่มเหล่านี้กระตุ้นสมองโดยตรง ไม่ต้องใช้ AI แปล",
  "Your words had feelings, but none a fly can feel yet, so nothing was sent to its brain.":
    "คำพูดของคุณมีความรู้สึก แต่แมลงวันยังรู้สึกไม่ได้ จึงไม่ได้ส่งอะไรเข้าสมอง",
  "The fly can't sense that.": "แมลงวันรับรู้สิ่งนี้ไม่ได้",
  "The model only has the inputs below. Try one of these:":
    "แบบจำลองมีแค่ประสาทสัมผัสด้านล่าง ลองอันใดอันหนึ่ง:",
  "No reading came back.": "ไม่ได้รับผลกลับมา",
  "No behavior crossed the threshold.": "ไม่มีพฤติกรรมไหนถึงเกณฑ์",
  "the server rejected that input (it must be 1–500 characters)":
    "เซิร์ฟเวอร์ไม่รับข้อความนี้ (ต้องยาว 1–500 ตัวอักษร)",
  "Wait for the current simulation to finish.":
    "รอให้การจำลองปัจจุบันเสร็จก่อน",
  "Type a message first.": "พิมพ์ข้อความก่อน",
  "Keep it to {n} characters.": "พิมพ์ได้ไม่เกิน {n} ตัวอักษร",
  "Could not load channels.": "โหลดประสาทสัมผัสไม่ได้",

  // ---------- lab page ----------
  "Fly lab": "แล็บแมลงวัน",
  "Teach the fly that a word means reward or punishment, then let 100 simulated flies choose between two words in a T-maze.":
    "สอนแมลงวันว่าคำหนึ่งหมายถึงรางวัลหรือการลงโทษ แล้วให้แมลงวันจำลอง 100 ตัวเลือกระหว่างสองคำในเขาวงกตรูปตัว T",
  "Connectome-wired rate model of the fly's memory centre — wiring from FlyWire v783; starting KC→MBON strengths assumed equal; firing-rate dynamics, not spikes.":
    "แบบจำลองอัตราการยิงของศูนย์ความจำแมลงวัน ต่อสายตามคอนเนกโทม FlyWire v783 กำหนดให้ความแรง KC→MBON เริ่มต้นเท่ากัน ใช้อัตราการยิง ไม่ใช่สไปก์",
  "Memory centre · T-maze": "ศูนย์ความจำ · เขาวงกตตัว T",
  "How to use the Lab": "วิธีใช้แล็บ",
  "guide-1":
    "<b>เลือกการทดลอง</b> <i>สอนด้วยรางวัล</i> สอนว่าคำหนึ่ง = รางวัล, <i>สอนด้วยการลงโทษ</i> สอนว่าคำหนึ่ง = การลงโทษ, <i>กลุ่มควบคุม</i> ไม่สอนเลย (ใช้เทียบ), <i>ลบความจำ</i> สอนแล้วค่อยลบ, <i>ตั้งเอง</i> ปรับได้ทุกอย่าง",
  "guide-2":
    "<b>เลือกแมลงวัน</b> <i>แมลงวันใหม่</i> เริ่มจากความจำว่างเปล่าและไม่บันทึกอะไร, <i>ความจำของแมลงวันตัวนี้</i> ต่อยอดจากสิ่งที่มันเคยเรียนและบันทึกผล (ดูได้ในแผงด้านข้าง)",
  "guide-3":
    "<b>เลือกสองคำ</b> <i>CS+</i> คือคำที่ถูกสอน, <i>CS−</i> คือคำเปรียบเทียบที่ให้ดมเฉยๆ แมลงวันได้กลิ่นแต่ละคำเป็นกลิ่นคงที่ ถ้าสองคำมี glomeruli ร่วมกัน จะแยกกลิ่นยากขึ้น",
  "guide-4":
    "<b>กดรัน</b> แมลงวันจำลอง 100 ตัวเดินเข้าเขาวงกตตัว T โดย CS+ อยู่แขนขวา และ CS− (หรืออากาศ) อยู่แขนซ้าย",
  "guide-5":
    "<b>อ่านผล</b> <i>PI</i> (ดัชนีความชอบ) อยู่ระหว่าง −1 ถึง +1: ค่าบวก = เดินเข้าหา CS+, ค่าลบ = หลีกเลี่ยง, ใกล้ 0 = ไม่มีความชอบ ส่วน ± คือความไม่แน่นอน",
  "guide-tip":
    "ลองครั้งแรก: เลือก <i>สอนด้วยรางวัล</i> ใช้คำ “treat” กับ “smoke” แล้วกดรัน ผลที่คาดไว้คือ PI เป็นบวก",
  "① Experiment": "① การทดลอง",
  "② Words": "② คำ",
  "③ Run": "③ รัน",
  "① Pick an experiment": "① เลือกการทดลอง",
  "Which fly?": "ใช้แมลงวันตัวไหน?",
  "Fresh fly": "แมลงวันใหม่",
  "(empty memory, reproducible)": "(ความจำว่าง ทำซ้ำได้ผลเดิม)",
  "This fly's memory": "ความจำของแมลงวันตัวนี้",
  "(starts from the vault and saves the result)":
    "(เริ่มจากคลังความจำและบันทึกผล)",
  "Next: words": "ถัดไป: คำ",
  "② Pick the words": "② เลือกคำ",
  "The fly smells each word as a fixed odor; spelling means nothing to it.":
    "แมลงวันได้กลิ่นแต่ละคำเป็นกลิ่นคงที่ การสะกดไม่มีความหมายสำหรับมัน",
  "(paired with the teaching signal)": "(จับคู่กับสัญญาณสอน)",
  "(presented alone)": "(ให้ดมเฉยๆ)",
  "(tested only)": "(ใช้ทดสอบอย่างเดียว)",
  "(optional; blank tests against air)":
    "(ไม่บังคับ ถ้าเว้นว่างจะทดสอบกับอากาศ)",
  "Teaching signal": "สัญญาณสอน",
  "Reward (PAM dopamine)": "รางวัล (โดปามีน PAM)",
  "Punishment (PPL1 dopamine)": "การลงโทษ (โดปามีน PPL1)",
  Pairings: "จำนวนครั้งที่จับคู่",
  "Extinction trials": "จำนวนครั้งที่ลบความจำ",
  Back: "ย้อนกลับ",
  "Next: run": "ถัดไป: รัน",
  "③ Run": "③ รัน",
  "Run experiment": "รันการทดลอง",
  Trials: "รอบการฝึก",
  "T-maze test": "ทดสอบในเขาวงกตตัว T",
  "Reset fly": "รีเซ็ตแมลงวัน",
  "Naive control": "กลุ่มควบคุม (ไม่สอน)",
  Appetitive: "สอนด้วยรางวัล",
  Aversive: "สอนด้วยการลงโทษ",
  Extinction: "ลบความจำ",
  Custom: "ตั้งเอง",
  "Untrained flies split about evenly between two new odors (PI ≈ 0).":
    "แมลงวันที่ไม่ได้ถูกสอนจะแบ่งไปสองกลิ่นใหม่พอๆ กัน (PI ≈ 0)",
  "Flies that smell an odor while their reward dopamine neurons fire later walk toward it (PI > 0).":
    "แมลงวันที่ได้กลิ่นขณะเซลล์โดปามีนรางวัลทำงาน ต่อมาจะเดินเข้าหากลิ่นนั้น (PI > 0)",
  "Flies that smell an odor while their punishment dopamine neurons fire later avoid it (PI < 0).":
    "แมลงวันที่ได้กลิ่นขณะเซลล์โดปามีนลงโทษทำงาน ต่อมาจะหลีกเลี่ยงกลิ่นนั้น (PI < 0)",
  "After aversive training, smelling the odor alone again weakens the avoidance.":
    "หลังสอนด้วยการลงโทษ การให้ดมกลิ่นนั้นเฉยๆ ซ้ำจะทำให้การหลีกเลี่ยงลดลง",
  "Choose the teaching signal, the number of pairings and extinction trials; CS− is optional.":
    "เลือกสัญญาณสอน จำนวนครั้งที่จับคู่ และจำนวนครั้งที่ลบความจำ CS− ไม่บังคับ",
  "Not a valid word (1–30 characters, not only punctuation).":
    "คำไม่ถูกต้อง (1–30 ตัวอักษร และไม่ใช่เครื่องหมายล้วน)",
  "Could not look up this word's odor.": "หากลิ่นของคำนี้ไม่ได้",
  "Odor: glomeruli": "กลิ่น: glomeruli",
  "CS+ and CS− are the same word; pick two different words.":
    "CS+ กับ CS− เป็นคำเดียวกัน เลือกสองคำที่ต่างกัน",
  "The two words share {g} {list}, so they smell partly alike to the fly and are harder to tell apart.":
    "สองคำนี้มี {g} {list} ร่วมกัน จึงมีกลิ่นคล้ายกันบางส่วนและแยกยากขึ้น",
  "Type a valid CS+ word (1–30 characters).":
    "พิมพ์คำ CS+ ที่ถูกต้อง (1–30 ตัวอักษร)",
  "Type a valid CS− word (1–30 characters), or leave it blank.":
    "พิมพ์คำ CS− ที่ถูกต้อง (1–30 ตัวอักษร) หรือเว้นว่าง",
  "This experiment compares two words: type a CS− word.":
    "การทดลองนี้เปรียบเทียบสองคำ: พิมพ์คำ CS−",
  "Pick two different words.": "เลือกสองคำที่ต่างกัน",
  "{f} must be a whole number from {lo} to 12.":
    "{f} ต้องเป็นจำนวนเต็มตั้งแต่ {lo} ถึง 12",
  air: "อากาศ",
  "{n} pairings with reward": "จับคู่กับรางวัล {n} ครั้ง",
  "{n} pairings with punishment": "จับคู่กับการลงโทษ {n} ครั้ง",
  "{n} extinction trials": "ลบความจำ {n} ครั้ง",
  "this fly's memory": "ความจำของแมลงวันตัวนี้",
  "fresh fly": "แมลงวันใหม่",
  reward: "รางวัล",
  punishment: "การลงโทษ",
  "{w} alone": "{w} อย่างเดียว",
  "test {w}": "ทดสอบ {w}",
  "CS+ with {s}": "CS+ กับ{s}",
  "CS− alone": "CS− อย่างเดียว",
  "extinction: CS+ alone": "ลบความจำ: CS+ อย่างเดียว",
  "T-maze arm": "แขนเขาวงกต",
  "weak dopamine: this pairing taught little":
    "โดปามีนอ่อน: การจับคู่ครั้งนี้สอนได้น้อย",
  "{a} of {n} flies chose '{w}' · PI {pi} ± {se}":
    "แมลงวัน {a} จาก {n} ตัวเลือก '{w}' · PI {pi} ± {se}",
  "expected PI": "PI ที่คาดไว้",
  "the average over the flies' choice probabilities":
    "ค่าเฉลี่ยของความน่าจะเป็นที่แมลงวันแต่ละตัวจะเลือก",
  "'{w}' vs air: PI {pi} (expected {e})":
    "'{w}' เทียบอากาศ: PI {pi} (คาดไว้ {e})",
  "Weak teaching signal on trial {t}: those pairings taught little.":
    "สัญญาณสอนอ่อนในรอบที่ {t}: การจับคู่เหล่านั้นสอนได้น้อย",
  "Saved to vault: {n}": "บันทึกลงคลังแล้ว: {n}",
  "Memory updated: '{w}'": "อัปเดตความจำแล้ว: '{w}'",
  "Memory unchanged (no training)": "ความจำไม่เปลี่ยน (ไม่ได้สอน)",
  "Fresh fly: nothing saved to the vault.":
    "แมลงวันใหม่: ไม่ได้บันทึกอะไรลงคลัง",
  "Flies showed no clear preference between '{a}' and {o} (PI {pi})":
    "แมลงวันไม่ได้ชอบ '{a}' หรือ {o} อย่างชัดเจน (PI {pi})",
  "Flies approached '{a}' over {o} (PI {pi})":
    "แมลงวันเข้าหา '{a}' มากกว่า {o} (PI {pi})",
  "Flies avoided '{a}' over {o} (PI {pi})":
    "แมลงวันหลีกเลี่ยง '{a}' มากกว่า {o} (PI {pi})",
  "An experiment is already running.": "มีการทดลองกำลังรันอยู่",
  "Starting…": "กำลังเริ่ม…",
  "The server rejected the experiment: {e}":
    "เซิร์ฟเวอร์ไม่รับการทดลองนี้: {e}",
  "The server lost this experiment (was it restarted?). Memory is unchanged.":
    "เซิร์ฟเวอร์หาการทดลองนี้ไม่เจอ (ถูกรีสตาร์ตหรือเปล่า?) ความจำไม่เปลี่ยน",
  "Could not read the experiment: {e}": "อ่านการทดลองไม่ได้: {e}",
  "Lost contact with the server.": "ขาดการติดต่อกับเซิร์ฟเวอร์",
  " The run may still complete — check the memory panel.":
    " การรันอาจยังเสร็จได้ ลองดูแผงความจำ",
  "Unexpected job state: {s}": "สถานะงานผิดปกติ: {s}",
  "Waiting for the brain (another simulation is running)…":
    "รอสมองอยู่ (มีการจำลองอื่นกำลังรัน)…",
  "Running trial {i} of {n}…": "กำลังรันรอบที่ {i} จาก {n}…",
  "The experiment failed: {e}. Memory is unchanged.":
    "การทดลองล้มเหลว: {e} ความจำไม่เปลี่ยน",
  "unknown error": "ข้อผิดพลาดที่ไม่รู้จัก",
  "Done: {n} trials.": "เสร็จแล้ว: {n} รอบ",
  "Could not load the fly's memory.": "โหลดความจำของแมลงวันไม่ได้",
  "No words learned yet.": "ยังไม่ได้เรียนคำไหนเลย",
  approach: "เข้าหา",
  avoid: "หลีกเลี่ยง",
  neutral: "เฉยๆ",
  "PI vs air {pi} · scale {s}": "PI เทียบอากาศ {pi} · สเกล {s}",
  "Reset the fly? Its learned words move to the vault's Archive folder and it starts with an empty memory.":
    "รีเซ็ตแมลงวันไหม? คำที่มันเรียนแล้วจะย้ายไปโฟลเดอร์ Archive ในคลัง และมันจะเริ่มใหม่ด้วยความจำว่างเปล่า",
  "Resetting…": "กำลังรีเซ็ต…",
  "Reset failed: {e}": "รีเซ็ตไม่สำเร็จ: {e}",
  "Archived to {p}": "ย้ายไปเก็บที่ {p}",

  // ---------- lab: train it to answer ----------
  "Train it to answer": "ฝึกให้ตอบ",
  "Give each question a cue word, the right answer and 1 to 3 wrong ones. Then ask in Chat with a message that contains the cue.":
    "ใส่คำสำคัญของแต่ละคำถาม คำตอบที่ถูก และคำตอบที่ผิด 1–3 คำ แล้วไปถามในแชตด้วยข้อความที่มีคำสำคัญนั้น",
  "The fly memorises these pairs; it doesn't understand them. About 10 questions is its limit.":
    "แมลงวันจำคู่เหล่านี้ได้ แต่ไม่ได้เข้าใจความหมาย จำได้ราว 10 คำถามเป็นอย่างมาก",
  "Cue word": "คำสำคัญ",
  "Right answer": "คำตอบที่ถูก",
  "Wrong answers (space or comma between)":
    "คำตอบที่ผิด (คั่นด้วยเว้นวรรคหรือจุลภาค)",
  "the cue must be one word (no spaces)":
    "คำสำคัญต้องเป็นคำเดียว (ไม่มีเว้นวรรค)",
  "the right answer must be one word (no spaces)":
    "คำตอบที่ถูกต้องเป็นคำเดียว (ไม่มีเว้นวรรค)",
  "Add question": "เพิ่มคำถาม",
  Train: "ฝึก",
  "Remove question {n}": "ลบคำถามที่ {n}",
  "Question {n}: cue word": "คำถามที่ {n}: คำสำคัญ",
  "Question {n}: right answer": "คำถามที่ {n}: คำตอบที่ถูก",
  "Question {n}: wrong answers": "คำถามที่ {n}: คำตอบที่ผิด",
  "{a} of {n} flies answered '{w}'": "แมลงวัน {a} จาก {n} ตัวตอบ '{w}'",
  "{c} of {t} right": "ตอบถูก {c} จาก {t} ข้อ",
  "Trained answers: {c} of {t} right": "ฝึกตอบแล้ว: ถูก {c} จาก {t} ข้อ",
  "Training trial {i} of {n}…": "กำลังฝึกรอบที่ {i} จาก {n}…",
  "Training failed: {e}. The saved answers are unchanged.":
    "ฝึกไม่สำเร็จ: {e} คำตอบที่บันทึกไว้ไม่เปลี่ยน",
  "Done. Ask in Chat with a message that contains a cue word.":
    "เสร็จแล้ว ลองถามในแชตด้วยข้อความที่มีคำสำคัญ",
  "Question {n}:": "คำถามที่ {n}:",
  "Add at least 1 question": "เพิ่มคำถามอย่างน้อย 1 ข้อ",
  "The fly can learn at most 10 questions": "แมลงวันจำได้ไม่เกิน 10 คำถาม",
  "give a cue word and answers": "ใส่คำสำคัญและคำตอบ",
  "give 1 to 3 wrong answers": "ใส่คำตอบที่ผิด 1–3 คำ",
  "the answers must all be different": "คำตอบทุกคำต้องไม่ซ้ำกัน",
  "the cue can't also be an answer": "คำสำคัญเป็นคำตอบด้วยไม่ได้",
  "the cue must be a word of 1-30 characters (not only punctuation)":
    "คำสำคัญต้องเป็นคำยาว 1–30 ตัวอักษร (ไม่ใช่เครื่องหมายล้วน)",
  "the right answer must be a word of 1-30 characters (not only punctuation)":
    "คำตอบที่ถูกต้องเป็นคำยาว 1–30 ตัวอักษร (ไม่ใช่เครื่องหมายล้วน)",
  "a wrong answer must be a word of 1-30 characters (not only punctuation)":
    "คำตอบที่ผิดต้องเป็นคำยาว 1–30 ตัวอักษร (ไม่ใช่เครื่องหมายล้วน)",
  "The cue '{c}' is used twice": "คำสำคัญ '{c}' ถูกใช้ซ้ำ",

  // ---------- chat: the fly's trained answer ----------
  "The fly answers:": "แมลงวันตอบ:",
  "{a} of {n} flies picked it": "แมลงวัน {a} จาก {n} ตัวเลือกคำนี้",
  "The app found '{cue}' in your message; the brain chose from the answers you trained.":
    "แอปเจอคำว่า '{cue}' ในข้อความของคุณ ส่วนสมองเป็นคนเลือกจากคำตอบที่คุณฝึกไว้",

  // ---------- brain map ----------
  "See the brain 🧠": "ดูสมอง 🧠",
  "Hide details": "ซ่อนรายละเอียด",
  "It took your words as nice: to a fly, nice feels like a little sweet taste.":
    "มันรู้สึกว่าคำของคุณดี สำหรับแมลงวัน คำดีๆ เหมือนได้ชิมของหวานนิดๆ",
  "It took your words as mean: to a fly, mean feels like a bitter taste.":
    "มันรู้สึกว่าคำของคุณไม่ดี สำหรับแมลงวัน คำร้ายๆ เหมือนได้ชิมรสขม",
  "Refreshing the page clears the chat.": "รีเฟรชหน้าแล้วแชทจะหายไปนะ",
  "Copy text": "คัดลอกข้อความ",
  Close: "ปิด",
  "It remembers '{w}' from the Lab: it likes it.":
    "มันจำคำว่า '{w}' จากแล็บได้: มันชอบคำนี้",
  "It remembers '{w}' from the Lab: it stays away from it.":
    "มันจำคำว่า '{w}' จากแล็บได้: มันหลีกเลี่ยงคำนี้",
  "It remembers '{w}' from the Lab, but has no feeling about it.":
    "มันจำคำว่า '{w}' จากแล็บได้ แต่ไม่ได้รู้สึกอะไรกับคำนี้",
  "Your words felt both nice and a bit mean: to a fly, that's sweet and bitter at once.":
    "คำของคุณมีทั้งดีและไม่ดีปนกัน สำหรับแมลงวัน เหมือนได้ชิมหวานกับขมพร้อมกัน",
  "Export memory": "ส่งออกความจำ",
  "Import memory": "นำเข้าความจำ",
  "Load the memory in {f}? This fly's memory moves to the vault's Archive folder first.":
    "โหลดความจำจาก {f} ไหม? ความจำปัจจุบันของแมลงวันจะถูกย้ายไปเก็บในโฟลเดอร์ Archive ก่อน",
  "Loading the memory…": "กำลังโหลดความจำ…",
  "Memory loaded. Old memory archived.":
    "โหลดความจำแล้ว ความจำเดิมเก็บไว้ใน Archive",
  "This isn't a fly memory file.": "ไฟล์นี้ไม่ใช่ไฟล์ความจำของแมลงวัน",
  "This file is too big to be a fly's memory.":
    "ไฟล์นี้ใหญ่เกินกว่าจะเป็นความจำของแมลงวัน",
  Experiment: "การทดลอง",
  "Train answers": "ฝึกให้ตอบ",
  Memory: "ความจำ",
  "Say something to the fly…": "พูดอะไรกับแมลงวันก็ได้…",
  "Press and hold for more": "กดค้างเพื่อดูเพิ่ม",
  "Right-click or press Enter for more": "คลิกขวาหรือกด Enter เพื่อดูเพิ่ม",
  "Right-click a reply (or focus it and press Enter) to see its brain or details.":
    "คลิกขวาที่ข้อความของแมลงวัน (หรือเลือกแล้วกด Enter) เพื่อดูสมองหรือรายละเอียด",
  "Press and hold a reply to see its brain or details.":
    "กดค้างที่ข้อความของแมลงวันเพื่อดูสมองหรือรายละเอียด",
  "The fly's brain, replayed": "สมองแมลงวัน เล่นซ้ำจากการจำลอง",
  "Close brain map": "ปิดแผนที่สมอง",
  Play: "เล่น",
  Pause: "หยุด",
  Replay: "เล่นซ้ำ",
  "Time in the simulation": "เวลาในการจำลอง",
  "Firing above rest": "ยิงสัญญาณมากกว่าตอนพัก",
  "Where the message enters": "จุดที่ข้อความเข้ามา",
  Sensory: "ประสาทรับสัมผัส",
  "Optic lobes": "กลีบตา",
  "Central brain": "สมองส่วนกลาง",
  "Visual projection": "ส่งสัญญาณภาพ",
  Ascending: "ขาขึ้น (จากลำตัว)",
  Descending: "ขาลง (สั่งลำตัว)",
  Motor: "สั่งการกล้ามเนื้อ",
  "Neurons firing more than at rest, at their real positions (front view). Positions: FlyWire (Schlegel et al. 2024).":
    "เซลล์ประสาทที่ยิงสัญญาณมากกว่าตอนพัก ณ ตำแหน่งจริง (มองจากด้านหน้า) ตำแหน่ง: FlyWire (Schlegel et al. 2024)",
  "Loading the brain…": "กำลังโหลดสมอง…",
  "The brain map isn't available: run scripts/build_brain_map.py after downloading the FlyWire annotations.":
    "ยังใช้แผนที่สมองไม่ได้: ดาวน์โหลดข้อมูล FlyWire annotations แล้วรัน scripts/build_brain_map.py",
  "Brain map: {n} neurons fired above rest":
    "แผนที่สมอง: เซลล์ประสาท {n} ตัวยิงมากกว่าตอนพัก",
  "{n} of {total} neurons fired above rest":
    "เซลล์ประสาท {n} จาก {total} ตัวยิงมากกว่าตอนพัก",
  "No neuron fired more than at rest for this message.":
    "ไม่มีเซลล์ประสาทตัวไหนยิงมากกว่าตอนพักสำหรับข้อความนี้",
  "({h} not drawn: FlyWire has no position for them)":
    "(ไม่ได้วาด {h} ตัว: FlyWire ไม่มีตำแหน่งของเซลล์เหล่านี้)",

  // ---------- starter fly ----------
  "Start from the starter fly": "เริ่มจากแมลงวันตั้งต้น",
  "Start from the starter fly? This fly's memory moves to the vault's Archive folder first, then the starter fly's words and answers are loaded.":
    "เริ่มจากแมลงวันตั้งต้นไหม? ความจำของแมลงวันตัวนี้จะย้ายไปโฟลเดอร์ Archive ในคลังก่อน แล้วค่อยใส่คำและคำตอบของแมลงวันตั้งต้น",
  "Loading the starter fly…": "กำลังใส่แมลงวันตั้งต้น…",
  "The starter fly is loaded. Old memory archived.":
    "ใส่แมลงวันตั้งต้นแล้ว ความจำเดิมย้ายไปเก็บแล้ว",
  "The starter fly isn't in this copy of the project":
    "โปรเจกต์ชุดนี้ไม่มีแมลงวันตั้งต้น",

  // ---------- settings drawer ----------
  "Close settings": "ปิดการตั้งค่า",
  "Currently using:": "ตอนนี้ใช้:",
  "Translate with": "แปลด้วย",
  Auto: "อัตโนมัติ",
  "Local app": "แอปในเครื่อง",
  "Online API": "API ออนไลน์",
  Keywords: "คำสำคัญ",
  "Picks for you: Claude if a key is set, else Ollama, else a local AI app, else the online API, else keywords.":
    "เลือกให้อัตโนมัติ: Claude ถ้ามีคีย์ ถ้าไม่มีใช้ Ollama, แอป AI ในเครื่อง, API ออนไลน์ หรือคำสำคัญ ตามลำดับ",
  "Ollama (local). Free and private: a model running on this computer with Ollama.":
    "Ollama (ในเครื่อง) ฟรีและเป็นส่วนตัว: โมเดลที่รันบนคอมพิวเตอร์นี้ด้วย Ollama",
  "Local AI app. Free and private: a model loaded in LM Studio, Jan or llama.cpp on this computer. No key needed.":
    "แอป AI ในเครื่อง ฟรีและเป็นส่วนตัว: โมเดลที่โหลดใน LM Studio, Jan หรือ llama.cpp บนคอมพิวเตอร์นี้ ไม่ต้องใช้คีย์",
  "Online API (OpenAI-compatible): OpenAI, Groq, OpenRouter and others. Needs a base URL, model and key.":
    "API ออนไลน์ (แบบ OpenAI): OpenAI, Groq, OpenRouter และอื่นๆ ต้องใส่ Base URL, โมเดล และคีย์",
  "Anthropic's Claude: needs an API key.":
    "Claude ของ Anthropic: ต้องใช้ API key",
  "Free and instant: matches English and Thai word lists. No AI.":
    "ฟรีและเร็ว: จับคำจากรายการคำภาษาอังกฤษและไทย ไม่ใช้ AI",
  "Saved only on this computer (.env.flybrain.json, not uploaded).":
    "บันทึกไว้ในคอมพิวเตอร์นี้เท่านั้น (.env.flybrain.json ไม่ถูกอัปโหลด)",
  "No local AI app found — open LM Studio or Jan, load a model and start its local server, then refresh":
    "ไม่พบแอป AI ในเครื่อง เปิด LM Studio หรือ Jan โหลดโมเดลและเปิดเซิร์ฟเวอร์ในเครื่อง แล้วกดรีเฟรช",
  "Key saved ✓": "บันทึกคีย์แล้ว ✓",
  "Remove key": "ลบคีย์",
  "A key is set in the environment.": "มีคีย์ตั้งไว้ใน environment แล้ว",
  "Ollama (local)": "Ollama (ในเครื่อง)",
  Model: "โมเดล",
  Refresh: "รีเฟรช",
  Advanced: "ขั้นสูง",
  "Ollama host": "โฮสต์ Ollama",
  "Local AI app": "แอป AI ในเครื่อง",
  "In LM Studio, Jan or llama.cpp: load a model and start its local server.":
    "ใน LM Studio, Jan หรือ llama.cpp: โหลดโมเดลและเปิดเซิร์ฟเวอร์ในเครื่อง",
  "Fill in the address for": "กรอกที่อยู่ให้",
  "App address": "ที่อยู่แอป",
  "Found automatically": "หาให้อัตโนมัติ",
  "Online API (OpenAI-compatible)": "API ออนไลน์ (แบบ OpenAI)",
  "Base URL": "Base URL",
  "API key": "API key",
  "API key (optional)": "API key (ไม่บังคับ)",
  "Test translator": "ทดสอบตัวแปล",
  Save: "บันทึก",
  unknown: "ไม่ทราบ",
  "{m} (not installed)": "{m} (ยังไม่ได้ติดตั้ง)",
  "{m} (not loaded)": "{m} (ยังไม่ได้โหลด)",
  "First loaded model": "โมเดลแรกที่โหลดไว้",
  "Loading…": "กำลังโหลด…",
  "Could not load settings.": "โหลดการตั้งค่าไม่ได้",
  "Looking for a local AI app…": "กำลังหาแอป AI ในเครื่อง…",
  "Must be an app on this computer (http://127.0.0.1:…)":
    "ต้องเป็นแอปบนคอมพิวเตอร์นี้ (http://127.0.0.1:…)",
  "The app is running at {u} but has no model loaded.":
    "แอปรันอยู่ที่ {u} แต่ยังไม่ได้โหลดโมเดล",
  "{n} model loaded at {u}.": "โหลดไว้ {n} โมเดลที่ {u}",
  "{n} models loaded at {u}.": "โหลดไว้ {n} โมเดลที่ {u}",
  "Looking for Ollama models…": "กำลังหาโมเดล Ollama…",
  "Ollama isn't running — start it, then refresh":
    "Ollama ไม่ได้เปิดอยู่ เปิดแล้วกดรีเฟรช",
  "{n} model installed.": "ติดตั้งไว้ {n} โมเดล",
  "{n} models installed.": "ติดตั้งไว้ {n} โมเดล",
  "Ollama is running but has no models (ollama pull qwen3:8b).":
    "Ollama เปิดอยู่แต่ไม่มีโมเดล (ollama pull qwen3:8b)",
  "Invalid value": "ค่าไม่ถูกต้อง",
  "Must start with http:// or https://":
    "ต้องขึ้นต้นด้วย http:// หรือ https://",
  "Fix the highlighted fields.": "แก้ช่องที่ไฮไลต์ไว้",
  "Nothing changed.": "ไม่มีอะไรเปลี่ยน",
  "Saving…": "กำลังบันทึก…",
  "Saved. Now using {a}.": "บันทึกแล้ว ตอนนี้ใช้ {a}",
  "Could not save settings.": "บันทึกการตั้งค่าไม่ได้",
  "Removing…": "กำลังลบ…",
  "Key removed.": "ลบคีย์แล้ว",
  "Could not remove the key.": "ลบคีย์ไม่ได้",
  "Testing…": "กำลังทดสอบ…",
  "Testing “here's some sugar water”…": "กำลังทดสอบ “here's some sugar water”…",
  "“here's some sugar water” → translated by {s} in {t} s":
    "“here's some sugar water” → แปลโดย {s} ใน {t} วินาที",
  "The test failed ({e}).": "ทดสอบไม่ผ่าน ({e})",
};

function t(text, vars) {
  let out = LANG === "th" && TH[text] != null ? TH[text] : text;
  if (vars)
    out = out.replace(/\{(\w+)\}/g, (m, k) =>
      k in vars ? String(vars[k]) : m,
    );
  return out;
}

// "sugar · med" / "not sent (under 15%)" from the server, in the page language
function tSends(s) {
  if (LANG !== "th" || !s) return s;
  const under = /^not sent \(under (\d+)%\)$/.exec(s);
  if (under) return t("not sent (under {n}%)", { n: under[1] });
  return s
    .split(" · ")
    .map((p) => t(p))
    .join(" · ");
}

function applyI18n(root) {
  if (LANG !== "th") return;
  const scope = root || document;
  for (const n of scope.querySelectorAll("[data-i18n]")) {
    const key = n.dataset.i18n || n.textContent.trim().replace(/\s+/g, " ");
    if (TH[key] != null) n.textContent = TH[key];
  }
  for (const n of scope.querySelectorAll("[data-i18n-html]")) {
    const key = n.dataset.i18nHtml;
    if (TH[key] != null) n.innerHTML = TH[key]; // trusted: markup from this file only
  }
  for (const n of scope.querySelectorAll("[data-i18n-attr]")) {
    for (const a of n.dataset.i18nAttr.split(",")) {
      const v = n.getAttribute(a.trim());
      if (v && TH[v] != null) n.setAttribute(a.trim(), TH[v]);
    }
  }
  if (TH[document.title] != null) document.title = TH[document.title];
}

// the EN | ไทย button, next to Settings
(function addLangSwitch() {
  const actions = document.querySelector(".nav-actions");
  if (!actions) return;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "lang-btn";
  btn.lang = LANG === "th" ? "en" : "th";
  btn.textContent = LANG === "th" ? "EN" : "ไทย";
  btn.setAttribute(
    "aria-label",
    LANG === "th" ? "Switch to English" : "เปลี่ยนเป็นภาษาไทย",
  );
  btn.addEventListener("click", () => {
    try {
      localStorage.setItem("fly-lang", LANG === "th" ? "en" : "th");
    } catch (e) {
      /* stays */
    }
    location.reload();
  });
  actions.prepend(btn);
})();

applyI18n();

// guest mode (server started with FLYBRAIN_GUEST=1): hide what a guest can't use (the server
// refuses it anyway); the "guest" class on <html> drives style.css
// no-lab mode (FLYBRAIN_NO_LAB=1, a hosted server): the "no-lab" class hides every Lab link
fetch("/api/mode")
  .then((r) => r.json())
  .then((m) => {
    if (m && m.guest) document.documentElement.classList.add("guest");
    if (m && m.lab === false) document.documentElement.classList.add("no-lab");
  })
  .catch(() => {});
