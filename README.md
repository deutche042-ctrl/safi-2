# Safi-Studio — خطة المشروع الكاملة

> **حالة المشروع:** المحرك يعمل حتى P5: Q-DSP + GTCRN + ماسك Q-VOCAL،
> والإضافة MV3 مبنية ومختبرة على CI. لا بناء ولا اختبار على جهازك؛ كل شيء
> على GitHub Actions. الفولدر القديم `C:\Users\Mahmoud\Desktop\safi` لا يُمس.

## المشروع في سطر

محرك فصل موسيقى/كلام **مكتوب بأيدينا** (C++/WASM)، يعمل محليًا داخل
Chrome/Edge، بهدف **أعلى جودة ممكنة تحت سقف 500MB رام**، مع موديلات
اختيارية صغيرة فقط عند الحاجة.

## القواعد الثابتة

1. **سقف الرام: 500MB** لكل الطبقات والموديلات. أي شيء فوق ذلك خارج النطاق.
2. **السوفتوير أولاً**: المحرك DSP/Q-DSP هو المنتج. الموديل مجرد إضافة اختيارية.
3. **تقييم الجودة من 10** فقط: نقاء الصوت، فصل الموسيقى، الطبيعية، الوضوح،
   الأرتيفاكت، الاستقرار. لا نستخدم صيغة dB في وثائق الجودة.
4. **لا ادعاء بالكمال**: لا 99.99% ولا 10/10. أعلى هدف مسموح 8.5/10.
5. **fail-open**: أي فشل يرجع الصوت الأصلي؛ لا تاب صامت.
6. **محلي بالكامل**: لا باك-إند، لا تيليمتري، لا API مدفوع، لا remote code.
7. **الرخص**: Apache-2.0 للكود، ومكتبات/أوزان permissive فقط.
8. **القياس قبل الادعاء**: كل رقم جودة لازم يكون له اختبار ومرجع.

## ماذا نقرأ أولاً؟

| الملف | لماذا |
|---|---|
| [PLAN.md](PLAN.md) | الفهرس الرئيسي والمراحل |
| [docs/00-vision.md](docs/00-vision.md) | الرؤية والهدف |
| [docs/01-quality-model.md](docs/01-quality-model.md) | مقياس الـ10 نقاط |
| [docs/03-constraints.md](docs/03-constraints.md) | سقف 500MB والقيود |
| [docs/06-dsp-chain.md](docs/06-dsp-chain.md) | سلسلة Q-DSP |
| [docs/07-quantization.md](docs/07-quantization.md) | ابتكار التكميم |
| [docs/13-evaluation.md](docs/13-evaluation.md) | تقييم الجودة على صوت حقيقي |
| [ci/eval/README.md](ci/eval/README.md) | كوربوس CC0 وخط أنابيب القياس |

## هيكل الفولدر

```
Safi-Studio/
├─ README.md
├─ PLAN.md
├─ LICENSE / NOTICE
├─ engine/           ← C++20 + KISS FFT + C ABI
├─ extension/        ← MV3 shell (P3)
├─ models/           ← سجل الأوزان الخارجية (فارغ؛ Q-VOCAL مدمج في الكود)
├─ ci/               ← license gate + SBOM
├─ docs/             ← الوثائق + ADRs
├─ .github/workflows/ci.yml
└─ dist/             ← artifacts (gitignored)
```

## البناء والاختبار

- **ممنوع محليًا.** `engine/` يُبنى ويُختبر فقط على GitHub Actions.
- Jobs: `native` (ASan/UBSan + CTest)، `wasm` (Emscripten SIMD + Node smoke)،
  `e2e`، `quality` (كوربوس حقيقي)، `license` (رخص + SBOM)، `package`، `eval`.
- التفاصيل: [engine/README.md](engine/README.md) و[ci.yml](.github/workflows/ci.yml).

## المساهمون وأدوات التطوير

- **OpenCode** — تنفيذ المحرك، CI، والتقييم.
- **Claude Code** — مساعدة/مراجعة أثناء التطوير.
- **Z Code** — مساعدة أثناء التطوير.

> المستودع خاص. عينات `eval/local-audio/` للاختبار المحلي فقط، وليست تحت
> رخصة Apache-2.0، ولا تُشحن داخل الإضافة.

## خارج النطاق الآن

- أي أوزان خارجية غير permissive؛ Q-VOCAL مدمج ومدرَّب داخل المستودع.
- Firefox وAndroid (لاحقًا، بعد Chrome/Edge).
- النشر على المتجر (P5).
- أي مورد يتجاوز 500MB.
