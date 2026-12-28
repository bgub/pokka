export const LANGUAGES = [
  {
    code: "en",
    label: "English",
    voices: [
      { id: "en-us-f2", label: "US Female (Studio)", variety: "en-US" },
      { id: "en-us-m", label: "US Male", variety: "en-US" },
      { id: "en-us-m2", label: "US Male 2", variety: "en-US" },
      { id: "en-us-f", label: "US Female (Warm)", variety: "en-US" },
      { id: "en-gb-m2", label: "UK Male (Narrator)", variety: "en-GB" },
      { id: "en-gb-m", label: "UK Male", variety: "en-GB" },
      { id: "en-gb-f", label: "UK Female", variety: "en-GB" },
      { id: "en-au-m", label: "Australian Male", variety: "en-AU" },
    ],
    samples: [
      {
        label: "Numbers & heteronyms",
        text: "At 9:00 a.m. on Oct 14, Dr. Vance read the Q3 invoice from Worcestershire: $1,482.50. Please read it again before signing.",
      },
      {
        label: "Local privacy pitch",
        text: "Running Pokka Mini directly inside your browser means every word is synthesized on your own device with zero servers and zero API fees.",
      },
      {
        label: "Audiobook opening",
        text: "It was a bright cold day in April, and the clocks were striking thirteen. Outside the window, rain traced silver paths down the glass.",
      },
    ],
  },
  {
    code: "es",
    label: "Spanish (Español)",
    voices: [
      { id: "es", label: "Spanish Female" },
      { id: "es-m", label: "Spanish Male" },
    ],
    samples: [
      {
        label: "Español",
        text: "Buenos días. Este modelo de síntesis de voz funciona completamente en tu navegador, sin enviar ningún dato a servidores externos.",
      },
    ],
  },
  {
    code: "fr",
    label: "French (Français)",
    voices: [{ id: "fr", label: "French Studio" }],
    samples: [
      {
        label: "Français",
        text: "Bonjour ! La synthèse vocale tourne directement sur votre appareil grâce à WebGPU et WebAssembly, avec une latence de quelques millisecondes.",
      },
    ],
  },
  {
    code: "de",
    label: "German (Deutsch)",
    voices: [{ id: "de", label: "German Studio" }],
    samples: [
      {
        label: "Deutsch",
        text: "Guten Tag! Diese Sprachsynthese läuft vollständig lokal in Ihrem Browser, schnell und ohne Cloud-Verbindung.",
      },
    ],
  },
  {
    code: "it",
    label: "Italian (Italiano)",
    voices: [{ id: "it", label: "Italian Studio" }],
    samples: [
      {
        label: "Italiano",
        text: "Buongiorno! Questo modello genera voce naturale direttamente sul tuo dispositivo, in tempo reale e completamente offline.",
      },
    ],
  },
  {
    code: "pt",
    label: "Portuguese (Português)",
    voices: [
      { id: "pt", label: "Portuguese (BR)", variety: "pt-BR" },
      { id: "pt", label: "Portuguese (PT)", variety: "pt-PT" },
    ],
    samples: [
      {
        label: "Português",
        text: "Olá! Este sintetizador de voz roda localmente no seu navegador com latência ultrabaixa e suporte a quinze idiomas.",
      },
    ],
  },
  {
    code: "zh",
    label: "Mandarin (中文)",
    voices: [{ id: "zh", label: "Mandarin Studio" }],
    samples: [
      {
        label: "中文",
        text: "你好！这是一个完全在浏览器本地运行的开源语音合成模型，无需云端服务器即可实时生成自然流畅的语音。",
      },
    ],
  },
  {
    code: "ko",
    label: "Korean (한국어)",
    voices: [
      { id: "ko", label: "Korean Male" },
      { id: "ko-f", label: "Korean Female" },
    ],
    samples: [
      {
        label: "한국어",
        text: "안녕하세요! 이 음성 합성 모델은 서버 없이 브라우저에서 직접 실행되며, 빠르고 자연스러운 음성을 생성합니다.",
      },
    ],
  },
  {
    code: "ru",
    label: "Russian (Русский)",
    voices: [
      { id: "ru", label: "Russian Male" },
      { id: "ru-f", label: "Russian Female" },
    ],
    samples: [
      {
        label: "Русский",
        text: "Привет! Этот синтезатор речи работает полностью локально прямо в браузере, быстро и без подключения к облаку.",
      },
    ],
  },
  {
    code: "ar",
    label: "Arabic (العربية)",
    voices: [{ id: "ar", label: "Arabic (Egyptian speaker)", variety: "ar-MSA" }],
    samples: [
      {
        label: "العربية",
        text: "مرحباً! يعمل هذا النموذج لتحويل النص إلى كلام محلياً داخل المتصفح بسرعة عالية وبدون أي خوادم خارجية.",
      },
    ],
  },
  {
    code: "hi",
    label: "Hindi (हिन्दी)",
    voices: [
      { id: "hi", label: "Hindi Female" },
      { id: "hi-m", label: "Hindi Male" },
    ],
    samples: [
      {
        label: "हिन्दी",
        text: "नमस्ते! यह टेक्स्ट टू स्पीच मॉडल सीधे आपके ब्राउज़र में बिना किसी सर्वर के तेज़ी से चलता है।",
      },
    ],
  },
  {
    code: "cs",
    label: "Czech (Čeština)",
    voices: [{ id: "cs", label: "Czech (Default)" }],
    samples: [
      {
        label: "Čeština",
        text: "Dobrý den! Tento hlasový model běží přímo ve vašem prohlížeči lokálně a bez odesílání dat na server.",
      },
    ],
  },
  {
    code: "uk",
    label: "Ukrainian (Українська)",
    voices: [{ id: "uk", label: "Ukrainian (Default)" }],
    samples: [
      {
        label: "Українська",
        text: "Вітаю! Цей синтезатор мовлення працює повністю локально у вашому браузері без жодних серверів.",
      },
    ],
  },
  {
    code: "fa",
    label: "Persian (فارسی)",
    voices: [{ id: "fa", label: "Persian (Default)" }],
    samples: [
      {
        label: "فارسی",
        text: "سلام! این مدل تبدیل متن به گفتار به صورت کاملاً محلی در مرورگر شما اجرا می‌شود.",
      },
    ],
  },
];
