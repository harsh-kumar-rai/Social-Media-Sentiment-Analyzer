import streamlit as st
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.predictor import SentimentPredictor


st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎭", layout="centered")

st.markdown("""
<style>
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
    }
    .positive {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border: 2px solid #28a745;
        color: #155724;
    }
    .negative {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border: 2px solid #dc3545;
        color: #721c24;
    }
    .neutral {
        background: linear-gradient(135deg, #fff3cd, #ffeeba);
        border: 2px solid #ffc107;
        color: #856404;
    }

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor():
    model_path = os.path.join("models", "sentiment_model.joblib")
    if not os.path.exists(model_path):
        return None
    predictor = SentimentPredictor()
    predictor.load("models")
    return predictor


def main():
    st.title("🎭 Social Media Sentiment Analyzer")
    st.markdown("*Analyze the sentiment of any text using Machine Learning*")

    predictor = get_predictor()

    if predictor is None:
        st.error("Model not found. Run `python main.py` first to train the model.")
        return

    st.markdown("---")

    st.subheader("📝 Analyze Text")

    st.markdown("**Try a sample:**")
    col1, col2, col3 = st.columns(3)

    samples = {
        "😊 Positive": "I absolutely love this product! Best purchase ever!",
        "😠 Negative": "Terrible experience, the worst customer service ever.",
        "😐 Neutral": "The meeting has been moved to Thursday at 2 PM.",
    }

    selected = None
    with col1:
        if st.button("😊 Positive", use_container_width=True):
            selected = samples["😊 Positive"]
    with col2:
        if st.button("😠 Negative", use_container_width=True):
            selected = samples["😠 Negative"]
    with col3:
        if st.button("😐 Neutral", use_container_width=True):
            selected = samples["😐 Neutral"]

    user_input = st.text_area(
        "Enter your text:",
        value=selected if selected else "",
        height=120,
        placeholder="Type or paste any tweet, review, or comment...",
    )

    if st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True):
        if user_input.strip():
            with st.spinner("Analyzing..."):
                result = predictor.predict(user_input)

            sentiment = result["sentiment"]
            confidence = result["confidence"]

            emoji_map = {
                "Positive": "😊", "Negative": "😠",
                "Neutral": "😐"
            }
            css_class = sentiment.lower()
            emoji = emoji_map.get(sentiment, "🤔")

            st.markdown(f"""
            <div class="result-box {css_class}">
                <h2>{emoji} {sentiment}</h2>
                <p style="color: #666; margin-top: 0.5rem;">Confidence: {confidence:.1%}</p>
            </div>
            """, unsafe_allow_html=True)

            st.progress(confidence)

            with st.expander("See detailed probabilities"):
                for label, prob in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
                    icon = emoji_map.get(label, "")
                    st.markdown(f"{icon} **{label}**: {prob:.2%}")
                    st.progress(prob)

                st.markdown(f"**Cleaned text:** `{result['cleaned_text']}`")
        else:
            st.warning("Please enter some text first.")

    st.markdown("---")

    st.subheader("📋 Batch Analysis")
    st.markdown("Paste multiple lines to analyze them all at once.")

    batch_input = st.text_area(
        "Multiple texts (one per line):",
        height=150,
        placeholder="Line 1: First text\nLine 2: Second text\n...",
        key="batch",
    )

    if st.button("🔍 Analyze All", use_container_width=True):
        if batch_input.strip():
            lines = [l.strip() for l in batch_input.split("\n") if l.strip()]
            if len(lines) > 100:
                st.warning("Limited to first 100 lines.")
                lines = lines[:100]

            with st.spinner(f"Analyzing {len(lines)} texts..."):
                results = predictor.predict_batch(lines)

            emoji_map = {
                "Positive": "😊", "Negative": "😠",
                "Neutral": "😐"
            }

            table = []
            for r in results:
                table.append({
                    "Text": r["text"][:80] + ("..." if len(r["text"]) > 80 else ""),
                    "Sentiment": f"{emoji_map.get(r['sentiment'], '')} {r['sentiment']}",
                    "Confidence": f"{r['confidence']:.1%}",
                })
            st.table(table)

            sentiments = [r["sentiment"] for r in results]
            cols = st.columns(3)
            for i, label in enumerate(["Positive", "Negative", "Neutral"]):
                count = sentiments.count(label)
                pct = count / len(sentiments) * 100 if sentiments else 0
                cols[i].metric(f"{emoji_map[label]} {label}", f"{count} ({pct:.0f}%)")
        else:
            st.warning("Enter some texts first.")

    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #888; font-size: 0.85rem;'>"
        "Built with Python · Scikit-learn · NLTK · Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
