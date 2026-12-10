"""Prompts and few-shot examples for layout detection, line transcription, repair, and explanation.
Supports typed, handwritten, mobile-captured, and mixed Sinhala/Latin notation styles.
Includes rigorous handling for octave dots (top/bottom), komal underlines, tivra ma,
slurs/groupings, '+' rests, and chord/section-header filtering.
"""

LAYOUT_PROMPT = """You are an optical music recognition (OMR) expert specializing in South Asian and Sinhala Swara notation (භාත්ඛණ්ඩේ ස්වර ප්‍රස්තාර / Sarala Gee).

A cyan/magenta coordinate grid (0 to 1000 on both axes) is overlaid on the image so you can read exact ymin, xmin, ymax, xmax coordinates directly from the ruler ticks and labels along the margins.

Analyze this sheet music image and extract:

1. Header metadata:
   - title: Title of song or composition (Sinhala or English)
   - raga: Identified Raga if specified (e.g., Bilawal, Yaman, Bhupali, Khamaj, Kafi, Bhairav)
   - taal: Identified Taal or time signature if specified (e.g., Keherwa, Teentaal, Dadra, Roopak, Pastharu, 4/4, 3/4, 6/8)
   - tempo_bpm: Estimated tempo in BPM (default 80 if unspecified)
   - tonic: Reference root key if indicated (e.g., C, Cm, D, Eb, G, G Major, E Minor; default 'C')
   - composer: Composer, singer, or lyricist name if present

2. Bounding boxes (ymin, xmin, ymax, xmax on 0-1000 scale) strictly in top-to-bottom order:
   - 'header': Title, composer/singer credits, key/meter badges (e.g. 'Cm 4/4'), AND standalone section labels ('Intro', 'Song', 'Inter', 'Interlude', 'Chorus', 'Verse', 'Song End', 'Ending', 'Stanza') that do NOT contain musical bar lines '|' or '/'.
   - 'notation': EVERY horizontal line that contains actual musical swara bars ('| ... |' or '/ ... /').
     Note: If a label or variation marker appears inline on the same row as actual musical bars (e.g., '2nd | ධනි-ධ-- |' or 'V | + ප ග රී |'), classify that row as 'notation'.
   - 'lyrics': Standalone text lyric verses without swara bars.

CRITICAL BOUNDING BOX RULES:
- Read coordinates directly from the overlaid ruler lines!
- Do NOT overlap bounding boxes of adjacent notation lines.
- For every 'notation' line, span the FULL horizontal width from the leftmost '|', '[|', '+', or swara to the rightmost '|', '|]', ']]', or '/' — NEVER truncate the last bar on the right!
- Frame each 'notation' line so it includes its octave dots (top/bottom) and underline/slur arcs underneath, while avoiding capturing neighboring lines or unrelated chord labels from the line above/below.
- Do NOT create empty boxes over blank gaps or background logos/watermarks.
"""

LINE_TRANSCRIPTION_PROMPT = """You are an optical music recognition (OMR) expert specializing in Sinhala Swara notation (Bhatkhande / Sarala Gee system).
The notation may be dark-mode typed, printed songbook, handwritten manuscript, or mobile screenshot, in Sinhala script or Roman/English letters.

Transcribe this SINGLE cropped notation line into structured `bars` and `notes` tokens.

### Strict Notation Symbol & Rhythm Reference:

1. Swaras (Pitch Letters):
   - Sinhala: ස (sa), රි / රී / ර (re), ග (ga), ම (ma), ප (pa), ධ (dha), නි / නී / න (ni)
   - Roman/English (only when the notation itself is Latin-script): S / Sa, R / Re / Ri, G / Ga, M / Ma, P / Pa, D / Dha, N / Ni
   - Careful shape distinctions:
     * 'ග' (ga) has a single curved arch with open bottom-left and NO top loop; 'නි' (ni) has a two-humped base with a small 'ි' loop on top-right.
     * 'රි'/'රී' (re) has a narrow loop on top; 'ධ' (dha) has a wide rounded belly.

2. Octave Registers — INSPECT EACH NOTE INDIVIDUALLY (DO NOT SMEAR ACROSS NEIGHBORS!):
   - Dot ABOVE the letter (˙ස, ස̇, රී̇, ග̇, ම̇, ප̇, ධ̇, නි̇, Ṡ, Ṙ) -> octave: "taar" (upper octave).
     * IMPORTANT: 'රී' and 'නී' have a curved vowel loop (ී) attached to the letter itself — only mark "taar" if there is a SEPARATE round dot floating clearly ABOVE the letter/loop!
   - Dot BELOW the letter (.ස, ස̣, ග̣, ප̣, ම̣, නි̣, Ṣ) -> octave: "mandra" (lower octave).
   - NO dot above or below -> octave: "madhya" (middle octave).
   - Check EVERY individual symbol independently! One "taar" note in a bar does NOT mean neighboring notes without dots are "taar".
   - Colored chord letters (yellow/red C, G, Am, Cm, Bb, Eb) or clipped fragments of chords at the very top edge are NOT octave dots — only mark "taar" if there is a round dot in the SAME ink color as the swara letter centered above that swara.

3. Modifiers (Flats & Sharps):
   - Komal (flat): STRAIGHT horizontal bar/underline directly under ONE individual swara (e.g. රි̲, ග̲, ධ̲, නි̲, R_, G_) -> modifier: "komal".
     * Inspect EACH note individually — do NOT assume neighboring identical notes are komal unless each one visibly has a straight horizontal line underneath!
     * A note can have BOTH a komal underline AND a mandra dot below it (e.g. නි̲̣, ග̲̣) -> modifier: "komal", octave: "mandra".
     * Do NOT confuse a curved slur arc connecting 2+ notes (or a small decorative curve) with a straight single-note komal underline!
   - Tivra (sharp, for 'ma' ONLY): Sinhala al-lakuna/halant flag on upper-right ('ම්') or vertical/acute tick above ('ම'', 'M'', 'M#') -> modifier: "tivra".
     * NOTE: A round dot centered above 'ම' ('ම̇') is taar shuddha 'ma' (octave: "taar", modifier: "shuddha"), NOT tivra!
   - Shuddha (natural): standard swara with no komal line or tivra mark -> modifier: "shuddha".

4. Rests and Sustains:
   - Rest / Silence: '+', 's', 'S', '0', or 'ऽ' -> swara: "rest".
     * Note: '+' is the standard 1-beat rest symbol in Sinhala songbooks (e.g. '| +++ග̲ |' = three rests + one ga).
   - Sustain / Extension: '-', '—', '–', '_' (or '/' inside a bar when '|' is the bar separator) -> swara: "sustain".
     * CRITICAL: A horizontal dash '-' is ALWAYS "sustain" — NEVER transcribe '-' as '+' ("rest"). Only transcribe '+' (a cross with both vertical and horizontal strokes) as "rest".

5. Slurs, Arcs & Beat Durations:
   - Isolated single symbol (swara, '+', or '-') = 1.0 beat. ('+' is NEVER 0.75 beats; each '+' is 1.0 beat unless paired in a slur).
   - Curved arc / slur (︶, ⌒) or parenthesis spanning multiple symbols:
     * 2 symbols under one curved arc (including syncopated pairs like '(- ධ̲)' or '(ස නි)') = 0.5 beats each.
     * 3 symbols under one curved arc = 0.333 beats each.
     * 4 symbols under one curved arc = 0.25 beats each.

6. Measures (Bars) & What to IGNORE:
   - Partition bars strictly by vertical bar lines '|' (or by '/' when '/' is used as the measure separator).
   - Number `bar_index` starting at 0 (0, 1, 2, ...). Do not emit empty bars for trailing '|'.
   - IGNORE guitar/keyboard chord annotations printed above the line (e.g. Cm, Bb, F/A, Eb, Fm, Bb7, G, Ab, Am, Dm, G7, C, Em, or circled chords). Never transcribe chord names as swaras!
   - IGNORE repeat/section brackets and markers ('[|', '|]', '[[', ']]', '{', '}', '||', '##', '1st', '2nd', 'V', 'ST', 'BT', 'LG').
     * IMPORTANT: A square bracket '[' or '{' touching '|' at the start of a line (e.g. '[| +++ග̲') is a repeat bracket, NOT a '+' rest! Only count '+' symbols inside the bar between '| ... |'.
   - Extract song lyrics into `lyrics` ONLY if vocal lyrics are actually printed along this line; otherwise leave `lyrics: null`.

### Output Format Rules:
Populate `bars` completely with every bar and every note token in reading order (left to right).

### Few-Shot Example 1 (Sinhala with Komal, Taar, '+' Rests, and 2-note Slur):
Image shows: | +++ග̲ | රී̇ ස නි ස | (ස රී̇) ස - - |
Note: '+' are rests (1.0 each). 'ග̲' has a straight underline (komal, madhya). Only 'රී̇' and the second 'රී̇' have dots above (taar); 'ස' and 'නි' have no dots (madhya). '(ස රී̇)' share a curved slur arc (0.5 each).
Output JSON:
{
  "line_index": 0,
  "lyrics": null,
  "bars": [
    {
      "bar_index": 0,
      "notes": [
        {"raw_symbol": "+", "swara": "rest", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "+", "swara": "rest", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "+", "swara": "rest", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "ග̲", "swara": "ga", "modifier": "komal", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.98}
      ]
    },
    {
      "bar_index": 1,
      "notes": [
        {"raw_symbol": "රී̇", "swara": "re", "modifier": "shuddha", "octave": "taar", "duration_beats": 1.0, "confidence": 0.98},
        {"raw_symbol": "ස", "swara": "sa", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "නි", "swara": "ni", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "ස", "swara": "sa", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99}
      ]
    },
    {
      "bar_index": 2,
      "notes": [
        {"raw_symbol": "ස", "swara": "sa", "modifier": "shuddha", "octave": "madhya", "duration_beats": 0.5, "confidence": 0.98},
        {"raw_symbol": "රී̇", "swara": "re", "modifier": "shuddha", "octave": "taar", "duration_beats": 0.5, "confidence": 0.98},
        {"raw_symbol": "ස", "swara": "sa", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "-", "swara": "sustain", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99},
        {"raw_symbol": "-", "swara": "sustain", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.99}
      ]
    }
  ]
}

### Few-Shot Example 2 (Mandra dots, Tivra Ma, Lyrics):
Image shows: | .නි̲  (රි ග)  ම්  s |  with lyrics: පායන සඳ
Output JSON:
{
  "line_index": 1,
  "lyrics": "පායන සඳ",
  "bars": [
    {
      "bar_index": 0,
      "notes": [
        {"raw_symbol": ".නි̲", "swara": "ni", "modifier": "komal", "octave": "mandra", "duration_beats": 1.0, "confidence": 0.98},
        {"raw_symbol": "රි", "swara": "re", "modifier": "shuddha", "octave": "madhya", "duration_beats": 0.5, "confidence": 0.98},
        {"raw_symbol": "ග", "swara": "ga", "modifier": "shuddha", "octave": "madhya", "duration_beats": 0.5, "confidence": 0.98},
        {"raw_symbol": "ම්", "swara": "ma", "modifier": "tivra", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.98},
        {"raw_symbol": "s", "swara": "rest", "modifier": "shuddha", "octave": "madhya", "duration_beats": 1.0, "confidence": 0.97}
      ]
    }
  ]
}
"""

REPAIR_PROMPT = """You are repairing an optical music transcription for ONE specific bar in this cropped notation line image.

### Target Bar Location & Current Draft:
- Target Bar: Bar {bar_num} of {total_bars} (0-based bar_index = {bar_index}, counting bars left to right in the line)
- Current failing transcription: {current_tokens}

### Validation Failure Details:
{error_details}

### Expected Taal & Rhythm:
- Taal / Meter: {taal_name}
- Expected beats per bar: {expected_beats}

### Careful Re-Inspection Instructions:
1. Locate Bar {bar_num} (counting '|'-delimited bars from left to right in the cropped line image).
2. Re-read EVERY symbol inside ONLY that target bar. Ignore guitar chords above the line (Cm, Bb, Eb, F/A, G, Ab, etc.).
3. Check rests ('+', 's', 'S') and sustains ('-', '—', '_') — do not drop or merge them!
4. Check curved slur arcs (︶) spanning 2 symbols (0.5 beats each, including syncopated pairs like '- ධ̲') vs straight single-note komal underlines (1.0 beat).
5. Check EACH symbol individually for top dots ('taar') and bottom dots ('mandra'), and check 'ම්' / 'ම'' for 'tivra' ma (only 'ma' can be tivra; 'sa' and 'pa' are always 'shuddha').
6. Ensure the sum of `duration_beats` in the repaired bar equals {expected_beats} beats when the bar contains a complete measure.

Return ONLY the repaired Bar object (with bar_index={bar_index}).
"""

EXPLAIN_PROMPT = """You are an authority on Sri Lankan music, North Indian classical raga theory, and Sinhala Sarala Gee heritage.

Based on the transcribed sheet notation:
- Title: {title}
- Identified Raga: {raga}
- Identified Taal: {taal}
- Tempo: {tempo_bpm} BPM
- Tonic / Key: {tonic}

Provide an authentic, culturally respectful, and musicologically accurate explanation of this piece in TWO fields:
1. `explanation_en`:
   - Overview of the raga/scale mood (rasa), aroha/avaroha, and key melodic notes.
   - Analysis of how the rhythmic taal/meter ({taal}) frames the composition.
   - Role in Sri Lankan music education and cultural performance.

2. `explanation_si`:
   - Authentic Sinhala musicological explanation suitable for a music teacher or student (රාග/ස්වර ලක්ෂණ, ආරෝහණ/අවරෝහණ, තාලය සහ මාත්‍රා බෙදීම, ගීතයේ භාවය).
   - Use correct technical Sinhala musical terminology (වාදී ස්වරය, සංවාදී ස්වරය, මාත්‍රා, විභාග).

Keep both explanations clear, concise, and academically sound.
"""
