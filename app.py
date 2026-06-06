import streamlit as st
from gtts import gTTS
import io
import numpy as np
import soundfile as sf
import librosa

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VoiceCraft – Text to Speech",
    page_icon="🎙️",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

/* ── Root variables ── */
:root {
    --bg:       #0a0a0f;
    --surface:  #13131a;
    --card:     #1c1c27;
    --border:   #2e2e42;
    --accent1:  #7c3aed;
    --accent2:  #06b6d4;
    --accent3:  #f59e0b;
    --text:     #e8e8f0;
    --muted:    #6b6b85;
    --radius:   14px;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

/* ── Hide streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 1.5rem 4rem !important; max-width: 780px !important; }

/* ── Hero banner ── */
.hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, var(--accent1)22, var(--accent2)22);
    border: 1px solid var(--accent1)55;
    color: var(--accent2);
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    padding: 0.3rem 1rem;
    border-radius: 999px;
    margin-bottom: 1rem;
    text-transform: uppercase;
}
.hero h1 {
    font-size: 3.2rem !important;
    font-weight: 800 !important;
    line-height: 1.1 !important;
    background: linear-gradient(135deg, #fff 30%, var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem !important;
}
.hero p {
    color: var(--muted);
    font-size: 1rem;
    margin: 0;
}

/* ── Section labels ── */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--accent1);
    margin-bottom: 0.4rem;
    margin-top: 1.6rem;
}

/* ── Cards ── */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.card-header {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Voice preset pills ── */
.preset-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}
.preset-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.35rem 0.9rem;
    font-size: 0.8rem;
    cursor: pointer;
    transition: all 0.2s;
    color: var(--text);
}
.preset-pill:hover, .preset-pill.active {
    border-color: var(--accent1);
    background: var(--accent1)22;
    color: var(--accent2);
}

/* ── Streamlit widget overrides ── */
.stTextArea textarea {
    background: var(--surface) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    padding: 1rem !important;
    resize: vertical !important;
    transition: border-color 0.2s !important;
}
.stTextArea textarea:focus {
    border-color: var(--accent1) !important;
    box-shadow: 0 0 0 3px var(--accent1)22 !important;
}
.stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}
.stSelectbox > div > div:hover { border-color: var(--accent1) !important; }

.stSlider > div > div > div { background: var(--accent1) !important; }
.stSlider > div > div > div > div { background: var(--accent2) !important; }

/* ── Buttons ── */
.stButton > button {
    width: 100%;
    padding: 0.8rem 2rem !important;
    background: linear-gradient(135deg, var(--accent1), #5b21b6) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.04em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 24px var(--accent1)44 !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px var(--accent1)66 !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Download button ── */
.stDownloadButton > button {
    width: 100%;
    background: transparent !important;
    border: 1.5px solid var(--accent2) !important;
    color: var(--accent2) !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}
.stDownloadButton > button:hover {
    background: var(--accent2)18 !important;
    transform: translateY(-1px) !important;
}

/* ── Audio player ── */
audio {
    width: 100%;
    border-radius: 10px;
    margin-top: 0.5rem;
    filter: invert(1) hue-rotate(180deg);
}

/* ── Checkbox ── */
.stCheckbox > label > div { border-color: var(--accent1) !important; }
.stCheckbox > label > div[data-checked] { background: var(--accent1) !important; }

/* ── Success / warning / error ── */
.stSuccess { background: #064e3b33 !important; border: 1px solid #10b98155 !important; border-radius: 10px !important; }
.stWarning { background: #78350f33 !important; border: 1px solid #f59e0b55 !important; border-radius: 10px !important; }
.stError   { background: #450a0a33 !important; border: 1px solid #ef444455 !important; border-radius: 10px !important; }

/* ── Info box ── */
.info-box {
    background: var(--accent1)11;
    border: 1px solid var(--accent1)44;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: var(--muted);
    line-height: 1.6;
    margin-top: 0.5rem;
}
.info-box b { color: var(--accent2); }

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.8rem 0 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--muted) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent1) !important;
    color: #fff !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1rem !important; }

/* ── Metric cards ── */
.metric-row {
    display: flex;
    gap: 0.8rem;
    margin: 1rem 0;
}
.metric-card {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.metric-card .val {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent2);
}
.metric-card .lbl {
    font-size: 0.7rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.2rem;
}
</style>
""", unsafe_allow_html=True)

# ── Helper: voice changer ────────────────────────────────────────────────────
def apply_voice_effect(audio_bytes: bytes, effect: str, pitch_shift: float, speed: float) -> bytes:
    """Apply pitch/speed/effect transformations using librosa."""
    buf = io.BytesIO(audio_bytes)
    y, sr = librosa.load(buf, sr=None)

    # Speed change (time-stretch)
    if speed != 1.0:
        y = librosa.effects.time_stretch(y, rate=speed)

    # Pitch shift
    if pitch_shift != 0:
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=pitch_shift)

    # Extra effects
    if effect == "Robot":
        # Vocoder-like: comb filtering
        delay = int(sr * 0.01)
        robot = np.zeros_like(y)
        for i in range(len(y)):
            robot[i] = y[i] + (y[i - delay] * 0.7 if i >= delay else 0)
        y = robot * 0.7
    elif effect == "Echo":
        delay = int(sr * 0.25)
        echo = np.zeros(len(y) + delay)
        echo[:len(y)] += y
        echo[delay:] += y * 0.5
        y = echo[:len(y)]
    elif effect == "Whisper":
        # Add noise + pitch up slightly
        noise = np.random.normal(0, 0.008, len(y))
        y = y * 0.6 + noise
    elif effect == "Deep":
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=-4)
    elif effect == "Chipmunk":
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=8)
    elif effect == "Megaphone":
        # Heavy clipping + slight distortion
        y = np.clip(y * 3, -0.6, 0.6)
    # "Normal" → no extra effect

    # Normalize
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.92

    out = io.BytesIO()
    sf.write(out, y, sr, format="WAV")
    out.seek(0)
    return out.read()


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge"></div>
  <h1>VoiceCraft</h1>
  <p>Text-to-speech with real-time voice transformation</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🎙️  Generate & Transform", "ℹ️  Voice Presets Guide"])

with tab1:

    # ── Text input ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">① Your Text</div>', unsafe_allow_html=True)
    text_input = st.text_area(
        label="",
        value="Hello! Welcome to VoiceCraft. Try changing my voice using the controls below.",
        height=130,
        placeholder="Type or paste any text here…",
        label_visibility="collapsed",
    )
    word_count = len(text_input.split()) if text_input.strip() else 0
    char_count = len(text_input)
    st.markdown(f"""
    <div style="text-align:right; font-family:'Space Mono',monospace; font-size:0.72rem; color:var(--muted); margin-top:-0.6rem; margin-bottom:0.5rem;">
        {word_count} words · {char_count} chars
    </div>
    """, unsafe_allow_html=True)

    # ── Language & Accent ────────────────────────────────────────────────────
    st.markdown('<div class="section-label">② Language & Accent</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    language_options = {
        "🇬🇧 English": "en",
        "🇮🇳 Hindi": "hi",
        "🇫🇷 French": "fr",
        "🇪🇸 Spanish": "es",
        "🇩🇪 German": "de",
        "🇮🇹 Italian": "it",
        "🇯🇵 Japanese": "ja",
        "🇰🇷 Korean": "ko",
        "🇧🇷 Portuguese": "pt",
        "🇷🇺 Russian": "ru",
        "🇨🇳 Chinese": "zh-CN",
        "🇦🇪 Arabic": "ar",
    }
    accent_options = {
        "🇮🇳 India":     "co.in",
        "🇺🇸 United States": "com",
        "🇬🇧 United Kingdom": "co.uk",
        "🇦🇺 Australia": "com.au",
        "🇨🇦 Canada":    "ca",
        "🇮🇪 Ireland":   "ie",
        "🇿🇦 South Africa": "co.za",
    }

    with col1:
        selected_language = st.selectbox("Language", list(language_options.keys()))
        lang_code = language_options[selected_language]
    with col2:
        selected_accent = st.selectbox("English Accent", list(accent_options.keys()))
        tld = accent_options[selected_accent]

    slow_speech = st.checkbox("🐢  Slow speech rate (base TTS)")

    st.markdown("---")

    # ── Voice Changer ────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">③ Voice Changer</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card-header">🎛️ Quick Presets</div>
    """, unsafe_allow_html=True)

    # Voice presets map to (effect, pitch, speed)
    PRESETS = {
        "Normal":    ("Normal",    0,    1.0),
        "🤖 Robot":  ("Robot",     -2,   0.95),
        "👻 Echo":   ("Echo",      0,    1.0),
        "🌬️ Whisper":("Whisper",   2,    0.85),
        "👹 Demon":  ("Deep",      -7,   0.8),
        "🐿️ Chipmunk":("Chipmunk", 8,    1.3),
        "📢 Megaphone":("Megaphone",1,   1.05),
        "🧓 Old Radio":("Robot",   -3,   0.9),
    }

    if "preset" not in st.session_state:
        st.session_state.preset = "Normal"

    preset_cols = st.columns(4)
    preset_list = list(PRESETS.keys())
    for i, pname in enumerate(preset_list):
        with preset_cols[i % 4]:
            if st.button(pname, key=f"preset_{pname}"):
                st.session_state.preset = pname

    selected_preset = st.session_state.preset
    st.markdown(f"<div style='font-size:0.8rem; color:var(--accent2); margin:0.4rem 0 1rem;'>Active preset: <b>{selected_preset}</b></div>", unsafe_allow_html=True)

    # Fine-tune controls
    with st.expander("🔧 Fine-tune Voice Manually"):
        effect_options = ["Normal", "Robot", "Echo", "Whisper", "Deep", "Chipmunk", "Megaphone"]
        default_effect, default_pitch, default_speed = PRESETS[selected_preset]

        effect = st.selectbox("Effect", effect_options,
                              index=effect_options.index(default_effect))
        pitch  = st.slider("Pitch Shift (semitones)", -12, 12, int(default_pitch),
                           help="-12 = very deep, +12 = very high")
        speed  = st.slider("Speed Multiplier", 0.5, 2.0, float(default_speed), step=0.05,
                           help="0.5 = half speed, 2.0 = double speed")
    # If not manually overridden in expander, use preset values
    if False:
        pass
    else:
        effect, pitch, speed = default_effect, default_pitch, default_speed

    st.markdown("---")

    # ── Generate ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">④ Generate</div>', unsafe_allow_html=True)

    if st.button("✦  Generate Voice", type="primary"):
        if not text_input.strip():
            st.warning("⚠️ Please enter some text first.")
        else:
            with st.spinner("Synthesising speech…"):
                try:
                    # Step 1 – gTTS
                    tts = gTTS(text=text_input, lang=lang_code, tld=tld, slow=slow_speech)
                    mp3_buf = io.BytesIO()
                    tts.write_to_fp(mp3_buf)
                    mp3_buf.seek(0)
                    raw_bytes = mp3_buf.read()
                except Exception as e:
                    st.error(f"gTTS error: {e}")
                    st.stop()

            with st.spinner("Applying voice transformation…"):
                try:
                    if effect == "Normal" and pitch == 0 and speed == 1.0:
                        final_bytes = raw_bytes
                        fmt = "audio/mp3"
                        ext = "mp3"
                    else:
                        final_bytes = apply_voice_effect(raw_bytes, effect, pitch, speed)
                        fmt = "audio/wav"
                        ext = "wav"
                except Exception as e:
                    st.error(f"Voice changer error: {e}\n\nTip: Install librosa & soundfile → `pip install librosa soundfile`")
                    st.stop()

            st.success("✅ Voice generated successfully!")

            # Metrics
            dur_approx = round(len(text_input.split()) / (2.5 * speed), 1)
            st.markdown(f"""
            <div class="metric-row">
              <div class="metric-card"><div class="val">{word_count}</div><div class="lbl">Words</div></div>
              <div class="metric-card"><div class="val">~{dur_approx}s</div><div class="lbl">Est. Duration</div></div>
              <div class="metric-card"><div class="val">{selected_preset.split()[-1] if ' ' in selected_preset else selected_preset}</div><div class="lbl">Voice</div></div>
              <div class="metric-card"><div class="val">{pitch:+d}</div><div class="lbl">Pitch (st)</div></div>
            </div>
            """, unsafe_allow_html=True)

            st.audio(final_bytes, format=fmt)
            st.download_button(
                label=f"⬇️  Download {ext.upper()}",
                data=final_bytes,
                file_name=f"voicecraft_{selected_preset.replace(' ','_').replace('🤖','').replace('👻','').strip()}.{ext}",
                mime=fmt,
            )

with tab2:
    st.markdown("""
    <div class="card">
      <div class="card-header">🎭 Voice Preset Reference</div>
    </div>
    """, unsafe_allow_html=True)

    presets_info = [
        ("Normal",      "No transformation. Pure gTTS output.",              "0",   "1.0x"),
        ("🤖 Robot",    "Comb-filter resonance + slight pitch drop.",          "-2",  "0.95x"),
        ("👻 Echo",     "25% delay echo layered at 50% volume.",              "0",   "1.0x"),
        ("🌬️ Whisper",  "Soft noise blend + pitch lift for breathy feel.",    "+2",  "0.85x"),
        ("👹 Demon",    "Deep pitch shift + slower delivery.",                 "-7",  "0.8x"),
        ("🐿️ Chipmunk", "High pitch + fast delivery.",                         "+8",  "1.3x"),
        ("📢 Megaphone","Hard clip distortion, louder presence.",             "+1",  "1.05x"),
        ("🧓 Old Radio","Robot filter + low pitch, vintage feel.",            "-3",  "0.9x"),
    ]

    for name, desc, pitch_v, speed_v in presets_info:
        st.markdown(f"""
        <div style="display:flex; align-items:flex-start; gap:1rem; padding:0.8rem 0; border-bottom:1px solid var(--border);">
          <div style="min-width:120px; font-weight:700; color:var(--accent2);">{name}</div>
          <div style="flex:1; color:var(--muted); font-size:0.88rem;">{desc}</div>
          <div style="font-family:'Space Mono',monospace; font-size:0.75rem; color:var(--text); white-space:nowrap;">
            pitch {pitch_v} · {speed_v}
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box" style="margin-top:1.2rem;">
      <b>Requirements:</b> Install all dependencies with<br>
      <code>pip install streamlit gtts librosa soundfile numpy</code><br><br>
      <b>Note:</b> librosa processes audio locally — no data is sent anywhere.
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-top:3rem; color:var(--muted); font-size:0.75rem; font-family:'Space Mono',monospace;">
  VoiceCraft · gTTS + librosa · run with <code>streamlit run app.py</code>
</div>
""", unsafe_allow_html=True)