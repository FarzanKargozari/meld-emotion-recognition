"""Interactive demo. Run with: MELD_RUN=bundles/roberta_context3 streamlit run app/demo.py"""

import os
from pathlib import Path

import streamlit as st

from meld_emotion.predict import EmotionPredictor, Line, LineTooLongError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "bundles" / "roberta_context3"
# Written for this demo; none of these lines come from MELD.
EXAMPLES = {
    "The car": [("Alex", "I have to tell you something."), ("Sam", "Okay, what is it?"),
                ("Alex", "I sold it this morning."), ("Sam", "You did WHAT with my car?")],
    "The results": [("Noor", "The letter came today."), ("Ben", "And? Open it!"),
                    ("Noor", "I got in! I actually got in!")],
    "The empty chair": [("Mia", "He always sat right there."), ("Leo", "I know."),
                        ("Mia", "I keep expecting him to walk in.")],
    "The plan": [("Kai", "Shall we meet at six?"), ("Ana", "Six works for me.")],
}


@st.cache_resource(show_spinner="Loading the model")
def load(folder):
    return EmotionPredictor(folder)


def read_lines(rows):
    """Keep complete rows in order; the last one is the line to classify."""
    return [Line(str(row["Line"]).strip(), str(row.get("Speaker") or "Speaker").strip() or "Speaker")
            for row in rows if str(row.get("Line") or "").strip()]


def show_probabilities(probabilities):
    for emotion, value in probabilities.items():
        name, bar, number = st.columns([2, 7, 1.4], vertical_alignment="center")
        name.write(emotion)
        bar.progress(value)
        number.write(f"{value:.0%}")


def main():
    st.set_page_config(page_title="Emotion in conversation", layout="wide")
    st.title("Emotion in conversation")
    st.write("Write a short conversation. The model reads the **last line**, with up to three lines "
             "before it, and gives a probability for each of seven emotions.")

    folder = Path(os.environ.get("MELD_RUN", DEFAULT_BUNDLE))
    if not folder.is_dir():
        st.warning("No model found. Trained weights are not distributed with this project.")
        st.write("Train a seed, export it, then start the demo again:")
        st.code("meld-export --run artifacts/roberta_context3/seed_123 --output bundles/roberta_context3\n"
                "streamlit run app/demo.py", language="bash")
        st.stop()
    predictor = load(str(folder))

    left, right = st.columns(2, gap="large")
    with left:
        choice = st.selectbox("Start from an example", list(EXAMPLES))
        rows = st.data_editor([{"Speaker": speaker, "Line": text} for speaker, text in EXAMPLES[choice]],
                              num_rows="dynamic", width="stretch", key=f"lines_{choice}",
                              column_config={
                                  "Line": st.column_config.TextColumn(width="large", max_chars=1000)})
        st.caption("Edit any cell, or add a row at the bottom. Text stays on this computer.")
        threshold = st.slider("Answer only when confidence is at least", 0.0, 1.0,
                              float(predictor.threshold or 0.5), 0.05)
        if predictor.abstain:
            st.caption(f"Default {predictor.threshold:.2f}: on MELD validation lines it answered "
                       f"{predictor.abstain['validation_coverage']:.0%} of lines and was right on "
                       f"{predictor.abstain['validation_accuracy']:.0%} of those.")

    lines = read_lines(rows)
    with right:
        if not lines:
            st.info("Add at least one line.")
            st.stop()
        target, context = lines[-1], lines[:-1]
        try:
            result = predictor.predict(target, context)
            alone = predictor.predict(target)
        except LineTooLongError as error:
            st.error(f"{error}. Please shorten the last line.")
            st.stop()
        st.markdown("**Line to classify**")
        st.text(target.text)
        if result["confidence"] >= threshold:
            st.subheader(f"{result['emotion'].capitalize()}, {result['confidence']:.0%} confident")
        else:
            st.subheader("Not sure")
            st.write(f"The best guess is {result['emotion']} at {result['confidence']:.0%}, "
                     "below the level you set.")
        show_probabilities(result["probabilities"])
        used = context[-predictor.config["context_size"]:] if predictor.config["context_size"] else []
        if used:
            st.write(f"Without the earlier lines: **{alone['emotion']}**, {alone['confidence']:.0%}.")
        with st.expander(f"Earlier lines the model read ({len(used)})"):
            for item in used:
                st.text(f"{item.speaker}: {item.text}")
            if not predictor.config["use_speakers"]:
                st.caption("Speaker names are shown for you. The model does not read them.")

    st.divider()
    st.caption("Research demo, trained on scripted lines from one TV show. A prediction is a guess from "
               "text, not evidence of how a person feels. Do not use it to make decisions about people.")


main()
