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

  function _buildSystemPrompt(language) {
    const lang = language || 'English';
    return (
      'You are an expert sign language interpreter. ' +
      'The user gives you a sequence of sign language gloss words (all caps). ' +
      `Convert them into one natural, grammatically correct ${lang} sentence. ` +
      'Output ONLY the sentence — no explanation, no quotes, no extra text.'
    );
  }

  function _buildUserPrompt(words, language) {
    const lang = language || 'English';
    return `Gloss: ${words.join(' ')}\n${lang} sentence:`;
  }

  async function pollinationsComplete(words, language) {
    const resp = await fetch('https://text.pollinations.ai/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: [
          { role: 'system', content: _buildSystemPrompt(language) },
          { role: 'user',   content: _buildUserPrompt(words, language) },
        ],
        model: 'openai',
        seed: 42,
      }),
    });

    if (!resp.ok) throw new Error(`Pollinations HTTP ${resp.status}`);
    const raw = (await resp.text()).trim();
    if (!raw) throw new Error('Empty response from Pollinations');

    return raw.replace(/^[""\u201c''\u2018`]+|[""\u201d''\u2019`]+$/g, '').trim();
  }

  async function geminiComplete(words, apiKey, language) {
    const lang = language || 'English';
    const prompt =
      'You are an expert sign language interpreter.\n' +
      'Convert these sign language gloss words into one natural, ' +
      `grammatically correct ${lang} sentence.\n` +
      'Output ONLY the sentence — no explanation, no extra text.\n\n' +
      `Gloss: ${words.join(' ')}\n${lang}:`;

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
    return text.replace(/^[""\u201c''\u2018`]+|[""\u201d''\u2019`]+$/g, '').trim();
  }

  async function buildSentence(words, apiKey, language) {
    if (!words || words.length === 0) return { sentence: '', source: 'offline' };

    const lang = language || 'English';

    if (apiKey && apiKey.trim().length > 10) {
      try {
        const s = await geminiComplete(words, apiKey.trim(), lang);
        return { sentence: s, source: 'gemini' };
      } catch (e) {
        console.warn('[NLP] Gemini failed, trying Pollinations:', e.message);
      }
    }

    try {
      const s = await pollinationsComplete(words, lang);
      return { sentence: s, source: 'ai' };
    } catch (e) {
      console.warn('[NLP] Pollinations failed, using offline formatter:', e.message);
    }

    return { sentence: smartFormat(words), source: 'offline' };
  }

  return { buildSentence, smartFormat };
})();
