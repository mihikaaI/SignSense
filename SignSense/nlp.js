const NLPEngine = (() => {

  const PRONOUN = {
    'I':'I','YOU':'you','HE':'he','SHE':'she','IT':'it',
    'WE':'we','THEY':'they','ME':'me','HIM':'him','HER':'her',
    'US':'us','THEM':'them','MY':'my','YOUR':'your','HIS':'his',
    'ITS':'its','OUR':'our','THEIR':'their','MINE':'mine','YOURS':'yours',
  };
  const LOWERCASE = new Set([
    'A','AN','THE','AND','OR','BUT','IN','ON','AT','TO',
    'FOR','OF','WITH','BY','FROM','INTO','OVER','UNDER',
  ]);

  function smartFormat(words) {
    if (!words.length) return '';
    const tokens = words.map((raw, i) => {
      const w = raw.toUpperCase().trim();
      if (!w) return '';
      if (PRONOUN[w] !== undefined) return PRONOUN[w];
      if (i > 0 && LOWERCASE.has(w)) return raw.toLowerCase();
      return raw.charAt(0).toUpperCase() + raw.slice(1).toLowerCase();
    });
    if (tokens[0]) tokens[0] = tokens[0].charAt(0).toUpperCase() + tokens[0].slice(1);
    return tokens.filter(Boolean).join(' ') + '.';
  }

  async function pollinationsComplete(words) {
    const resp = await fetch('https://text.pollinations.ai/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: [
          {
            role: 'system',
            content:
              'You are an expert sign language interpreter. ' +
              'The user gives you a sequence of sign language gloss words (all caps). ' +
              'Convert them into one natural, grammatically correct English sentence. ' +
              'Output ONLY the sentence — no explanation, no quotes, no extra text.',
          },
          {
            role: 'user',
            content: `Gloss: ${words.join(' ')}\nEnglish sentence:`,
          },
        ],
        model: 'openai',
        seed: 42,
      }),
    });

    if (!resp.ok) throw new Error(`Pollinations HTTP ${resp.status}`);
    const raw = (await resp.text()).trim();
    if (!raw) throw new Error('Empty response from Pollinations');

    return raw.replace(/^["""''`]+|["""''`]+$/g, '').trim();
  }

  async function geminiComplete(words, apiKey) {
    const prompt =
      'You are an expert sign language interpreter.\n' +
      'Convert these sign language gloss words into one natural, ' +
      'grammatically correct English sentence.\n' +
      'Output ONLY the sentence — no explanation, no extra text.\n\n' +
      `Gloss: ${words.join(' ')}\nEnglish:`;

    const url =
      `https://generativelanguage.googleapis.com/v1beta/` +
      `models/gemini-2.0-flash:generateContent?key=${apiKey}`;

    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.2, maxOutputTokens: 120 },
      }),
    });

    if (!resp.ok) throw new Error(`Gemini HTTP ${resp.status}`);
    const data = await resp.json();
    const text = data?.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
    if (!text) throw new Error('Empty Gemini response');
    return text.replace(/^["""''`]+|["""''`]+$/g, '').trim();
  }

  
  async function buildSentence(words, apiKey) {
    if (!words || words.length === 0) return { sentence: '', source: 'offline' };

    if (apiKey && apiKey.trim().length > 10) {
      try {
        const s = await geminiComplete(words, apiKey.trim());
        return { sentence: s, source: 'gemini' };
      } catch (e) {
        console.warn('[NLP] Gemini failed, trying Pollinations:', e.message);
      }
    }

    try {
      const s = await pollinationsComplete(words);
      return { sentence: s, source: 'ai' };
    } catch (e) {
      console.warn('[NLP] Pollinations failed, using offline formatter:', e.message);
    }

    return { sentence: smartFormat(words), source: 'offline' };
  }

  return { buildSentence, smartFormat };
})();
