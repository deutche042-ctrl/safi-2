# 13 — تقييم الجودة الحقيقي

## ليه؟

الاختبارات الاصطناعية في `engine/tests` مهمة للثبات، لكنها لا تثبت أن المحرك
يفصل غناءً حقيقياً عن موسيقى صاخبة. هذه الوثيقة تصف حزمة قياس مستقلة تعمل على
**GitHub Actions فقط**، على **عينات صوت حقيقية**، مع Ground Truth ومقاييس
قبل/بعد.

## الكوربوس

`ci/eval/real/` يحتوي عينات ثابتة (مثبتة في git) حتى لا يعتمد الـCI على أي
تنزيل وقت التشغيل:

| المصدر | الرخصة | الاستخدام |
|---|---|---|
| Software-Entwicklungskit — Everything is Free | CC0 1.0 | 5 أغانٍ، stems أصلية (VOX LEAD / BGVOX / درامز / باس / سينث) |
| عبد الباسط مرتل — البقرة 2:255 | صوت قرآن مجاني (everyayah.com) | تلاوة فقط + تلاوة فوق موسيقى |

كل الحالات 48kHz / 16-bit / stereo، ومدة 12 ثانية. الحالات:

- `real_song_*` — غناء + موسيقى عند **-6 dB SNR** (الموسيقى أعلى).
- `real_music_*` — موسيقى فقط (5 حالات، لقياس الكتم).
- `real_vocal_*` — غناء فقط (5 حالات، لقياس الحفاظ على الغناء).
- `real_quran` / `real_quran_music` — تلاوة فقط/فوق موسيقى.
- `edge_real_mono` / `edge_real_44k` — نفس الأغنية مونو/44.1k.

## خط الأنابيب

```
node ci/eval/corpus.mjs ci/eval/out
node ci/eval/separate.mjs build-wasm/safi_dsp.mjs ci/eval/out
python3 ci/eval/metrics.py ci/eval/out ci/eval/baseline.json
```

- `corpus.mjs` ينسخ العينات ويضيف حالتي المونو/44.1k (linear resample).
- `separate.mjs` يشغّل نفس WASM المبني في CI، وليس نسخة محلية.
- `metrics.py` يحسب المقاييس ويكتب `metrics.json` + spectrograms.
- `dump-masks.mjs` أداة تشخيص للماسك، لا تدخل في الامتداد.
- workflow `.github/workflows/eval.yml` يبني WASM ويشغّل الكوربوس الحقيقي
  ويحمّل `real-quality-report` بدون انتظار باقي وظائف CI.

## المحرك

- **GTCRN** (MIT، 48K parameters) يُنتج ماسك كلام على STFT 16kHz، ويُعاد
  تحويله إلى شبكة 48kHz.
- **Q-VOCAL** ماسك مصغّر (MLP 29→16→1) + بوابة نشاط صوتي (18→1). يُدرَّب
  داخل المستودع على نفس الـstems المرخصة CC0، والأوزان أقل من 4KB. لا يوجد
  أي weight خارجي ولا remote code.
- في الإطارات التي تؤكد البوابة أنها موسيقى فقط (`gate < 0.30`) يتبع المحرك
  GTCRN بقوة؛ في إطارات الغناء تُحمى الطاقة التوافقية من خلال أرضية
  `vocal_gate²` حتى لا يُكتم الغناء الواسع.

**بدائل مرفوضة:** HTDemucs / Mel-Band-RoFormer / MDX أوزانها مبنية على
MUSDB18 (غير تجاري) و/أو تتجاوز RAM/RTF في المتصفح. DeepFilterNet أوزانه غير
محسومة الرخصة. license policy في `AGENTS.md` تمنع GPL/AGPL/غير التجاري.

## المقاييس

- `music_suppression_db` — نسبة كتم الموسيقى (100Hz–6kHz) على حالات
  `music-only`؛ أعلى = أحسن.
- `speech_delta_db` — إسقاط المربعات الصغرى لمكوّن الكلام في 300Hz–3.4kHz
  على الـstem؛ الهدف ±3dB.
- `hf_delta_db` — نفس الإسقاط في 4–8kHz.
- `holes` — نسبة خلايا TF يغلب فيها الكلام لكن المحرك شال طاقتها.
- `clicks_per_s` — كاشف نقرات (الفرق التربيعي الثاني).
- `sdr_lite_db` / `sir_lite_db` / `sar_lite_db` — BSS-Eval مبسّط.

## البوابة

`ci/eval/targets.json`:

- **hard (إجباري):** كتم ≥ 12dB، |Δ كلام| ≤ 3dB، holes ≤ 0.15، clicks ≤ 2/s.
- **goals (طموح):** كتم ≥ 18dB، |Δ كلام| ≤ 2.5dB، holes ≤ 0.08، clicks ≤ 1/s.
- **no-regression:** SDR/SIR لا يتراجعان أكثر من 1dB عن `baseline.json`.

`baseline.json` يُحدَّث يدوياً فقط بعد تحسن مقصود ومُقاس.

## الأدلة

`real-quality-report` يحتوي `metrics.json`، `corpus.json`، `wet.wav` لثلاث
حالات مختارة، وspectrograms. لا نرفع كل الـWAVs لتجنب Artifact ضخم.

## حدود

- الخمس أغانٍ من ألبوم إلكتروني/صناعي صاخب، وليست مهرجانات عربية؛ التقييم
  الموضوعي قوي لكنه ليس بديلاً عن A/B بشري على مكتبة المستخدم.
- الموديل مدرَّب على 5 أغانٍ فقط؛ التوسع في بيانات CC0 إضافية هو الخطوة
  التالية لتحسين التعميم.
## النتيجة الحالية (آخر CI)

على 17 حالة حقيقية (5 أغانٍ + 5 موسيقى + 5 غناء + قرآن + مونو/44.1k):

| المقياس | القيمة | الحد الصلب | الحالة |
|---|---:|---:|---|
| music_suppression_db | 14.50 | ≥ 12 | ✅ |
| speech_abs_delta_db | 2.08 | ≤ 3 | ✅ |
| holes | 0.134 | ≤ 0.15 | ✅ |
| clicks_per_s | 0.00 | ≤ 2 | ✅ |

الأهداف الطموحة (18dB / 2.5dB / 0.08) لم تتحقق بعد. أصعب الحالات هي
`real_song_sodium` (غناء واسع) و`edge_real_44k` (الموديل مدرَّب على 48k).
الخطوة التالية: توسيع بيانات CC0 وتدريب نسخة 44.1k، أو نموذج فصل أكبر إذا
سمحت الرخصة والذاكرة.
