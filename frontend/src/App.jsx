import React, { useState } from "react";
import axios from "axios";

function App() {
  const [newsText, setNewsText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleCheck = async () => {
    if (!newsText.trim()) {
      alert("Please enter news text to verify.");
      return;
    }
    setLoading(true);
    try {
      const res = await axios.post("http://127.0.0.1:5000/predict", { text: newsText });
      setResult(res.data);
    } catch (err) {
      alert("Error predicting news!");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.pageBackground}>
      <div style={styles.container}>
        <h1 style={styles.heading}>📰 Real-Time Fake News Detector</h1>
        <p style={styles.subtitle}>
          Enter any news headline or paragraph — the model will predict if it's REAL or FAKE.
        </p>

        <textarea
          style={styles.textarea}
          rows="6"
          placeholder="Paste your news text here..."
          value={newsText}
          onChange={(e) => setNewsText(e.target.value)}
        />

        <button style={styles.button} onClick={handleCheck} disabled={loading}>
          {loading ? "Checking..." : "Check News"}
        </button>

        {result && (
          <div style={styles.resultBox}>
            <h2 style={{ color: "#1a73e8" }}>🔍 Result Summary</h2>
            <p>
              <b>Model Prediction:</b> {result.ml_prediction}
            </p>
            <p>
              <b>Model Accuracy:</b> {result.model_accuracy}
            </p>
            <h3
              style={{
                color: result.ml_prediction === "real" ? "green" : "red",
                marginTop: "1rem",
              }}
            >
              {result.final_conclusion}
            </h3>
          </div>
        )}
      </div>
    </div>
  );
}

const styles = {
  pageBackground: {
    minHeight: "100vh",
    background: "linear-gradient(135deg, #a2c2e2 0%, #c9e8ff 50%, #e3f2fd 100%)",
    display: "flex",
    justifyContent: "center",
    alignItems: "center",
    padding: "2rem",
  },
  container: {
    maxWidth: "800px",
    width: "100%",
    padding: "2rem",
    borderRadius: "20px",
    backgroundColor: "rgba(255, 255, 255, 0.85)",
    boxShadow: "0 8px 32px rgba(31, 38, 135, 0.3)",
    backdropFilter: "blur(12px)",
    border: "1px solid rgba(255, 255, 255, 0.2)",
    textAlign: "center",
    fontFamily: "Poppins, sans-serif",
  },
  heading: {
    color: "#0d47a1",
    marginBottom: "0.5rem",
    fontWeight: "bold",
  },
  subtitle: {
    color: "#37474f",
    marginBottom: "1rem",
  },
  textarea: {
    width: "100%",
    borderRadius: "10px",
    border: "1px solid #90caf9",
    padding: "1rem",
    fontSize: "16px",
    resize: "none",
    backgroundColor: "#f9fcff",
  },
  button: {
    marginTop: "1rem",
    padding: "0.8rem 2rem",
    border: "none",
    borderRadius: "8px",
    backgroundColor: "#1a73e8",
    color: "white",
    fontSize: "16px",
    cursor: "pointer",
    transition: "all 0.3s ease",
  },
  resultBox: {
    marginTop: "2rem",
    textAlign: "left",
    backgroundColor: "#f7faff",
    borderRadius: "10px",
    padding: "1.5rem",
  },
};

export default App;
